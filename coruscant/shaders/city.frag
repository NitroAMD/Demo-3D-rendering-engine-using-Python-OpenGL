#version 460 core
/*
 * Pass 2b: Main 3D Scene Fragment Shader
 *
 * Implements FIVE of the seven cinematic GLSL effects right inside the surface
 * shading pass (outputting HDR linear radiance to attachment 0 and 2D screen
 * velocity to attachment 1):
 *   1. Shadow Mapping       (3x3 PCF soft shadows from the Sun depth map)
 *   2. Specular Reflections (GGX metallic highlights + Schlick Fresnel sky glint)
 *   3. Procedural Noise     (3D surface weathering/imperfections + lit windows!)
 *   4. Atmospheric Scattering (Distance & altitude aerial perspective haze)
 *   5. Motion Velocity MRT  (Exact screen-space motion vector for Motion Blur)
 *
 * Material tags (`vMaterial.z`):
 *   0.0 = Skyscraper facade (receives procedural illuminated windows)
 *   1.0 = Metallic dome / roof / trim / observation platform
 *   2.0 = HDR Emissive (spaceship ion thrusters, beacons, light collars -> Bloom!)
 *   3.0 = Spaceship brushed-alloy hull
 *   4.0 = Skybridge deck
 */

in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec3 vMaterial;
in vec4 vLightSpacePos;
in vec4 vCurrClip;
in vec4 vPrevClip;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity;

uniform sampler2D uShadowMap;
uniform vec3 uCameraPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uTime;

// Educational feature toggles (all = 1 in production; toggled individually in Example 03!)
uniform int uEnableShadows;
uniform int uEnableSpecular;
uniform int uEnableNoise;
uniform int uEnableAtmosphere;

const float PI = 3.14159265359;

// --- Procedural 3D Hash & Value Noise (for surface imperfections & windows) ---
float hash31(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float noise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0, 0, 0));
    float n100 = hash31(i + vec3(1, 0, 0));
    float n010 = hash31(i + vec3(0, 1, 0));
    float n110 = hash31(i + vec3(1, 1, 0));
    float n001 = hash31(i + vec3(0, 0, 1));
    float n101 = hash31(i + vec3(1, 0, 1));
    float n011 = hash31(i + vec3(0, 1, 1));
    float n111 = hash31(i + vec3(1, 1, 1));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

// --- 1. Shadow Mapping with 3x3 Percentage-Closer Filtering (PCF) ---
float computeShadow(vec4 lightSpacePos, vec3 N, vec3 L) {
    if (uEnableShadows == 0) {
        return 1.0;
    }
    vec3 proj = lightSpacePos.xyz / lightSpacePos.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }
    float bias = max(0.0018 * (1.0 - dot(N, L)), 0.0005);
    vec2 texelSize = 1.0 / vec2(textureSize(uShadowMap, 0));
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float closestDepth = texture(uShadowMap, proj.xy + vec2(x, y) * texelSize).r;
            lit += (proj.z - bias <= closestDepth) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

// --- 2. GGX Microfacet Specular BRDF ---
float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// --- Procedural Sky Reflection Environment Color ---
vec3 sampleSkyEnv(vec3 R, vec3 sunDir) {
    float elev = clamp(R.y, 0.0, 1.0);
    vec3 horizon = vec3(1.15, 0.58, 0.30);
    vec3 zenith  = vec3(0.08, 0.14, 0.32);
    vec3 env = mix(horizon, zenith, pow(elev, 0.55));
    float sunGlint = pow(max(dot(R, sunDir), 0.0), 32.0);
    return env + vec3(1.4, 0.9, 0.55) * sunGlint;
}

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);
    vec3 L = normalize(uSunDir);
    vec3 H = normalize(V + L);

    vec3 albedo = vColor;
    float metallic = clamp(vMaterial.x, 0.0, 1.0);
    float roughness = clamp(vMaterial.y, 0.08, 0.95);
    int matTag = int(vMaterial.z + 0.5);

    // --- Motion Velocity (NDC delta -> UV delta) ---
    vec2 currNDC = vCurrClip.xy / max(vCurrClip.w, 1e-5);
    vec2 prevNDC = vPrevClip.xy / max(vPrevClip.w, 1e-5);
    vec2 velocity = (currNDC - prevNDC) * 0.5;
    outVelocity = velocity;

    // --- Emissive Elements (Spaceship Engines, Beacons, Light Collars) ---
    if (matTag == 2) {
        // HDR emission (> 1.0) feeds directly into our Bloom bright-pass shader!
        float pulse = 0.92 + 0.08 * sin(uTime * 12.0 + vWorldPos.z * 0.1);
        vec3 emissive = albedo * 4.2 * pulse;
        // Apply atmospheric distance extinction so distant beacons soften naturally
        if (uEnableAtmosphere == 1) {
            float dist = length(vWorldPos - uCameraPos);
            float haze = 1.0 - exp(-dist * 0.00055);
            vec3 hazeCol = vec3(0.82, 0.46, 0.28);
            emissive = mix(emissive, hazeCol, haze * 0.72);
        }
        outColor = vec4(emissive, 1.0);
        return;
    }

    // --- 3. Procedural Noise: Surface Imperfections & Weathered Panels ---
    float panelGrain = 0.5;
    if (uEnableNoise == 1) {
        float macro = noise3D(vWorldPos * 0.045);
        float micro = noise3D(vWorldPos * 0.24);
        panelGrain = macro * 0.65 + micro * 0.35;
        albedo *= mix(0.82, 1.18, panelGrain);
        roughness = clamp(roughness + (panelGrain - 0.5) * 0.24, 0.10, 0.92);
        // Subtle normal perturbation simulating architectural plating seams
        vec3 bump = vec3(
            noise3D(vWorldPos * 0.18 + vec3(1.7, 0.0, 0.0)) - 0.5,
            noise3D(vWorldPos * 0.18 + vec3(0.0, 2.3, 0.0)) - 0.5,
            noise3D(vWorldPos * 0.18 + vec3(0.0, 0.0, 3.1)) - 0.5
        );
        N = normalize(N + bump * 0.09);
    }

    // --- Direct Sunlight + Shadow Mapping ---
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float shadow = computeShadow(vLightSpacePos, N, L);

    vec3 diffuse = (1.0 - metallic) * albedo / PI;
    vec3 directLight = diffuse * uSunColor * NdotL * shadow * 2.4;

    // --- 4. Specular Reflections (Direct GGX + Fresnel Sky/Sun Reflection) ---
    vec3 specLight = vec3(0.0);
    if (uEnableSpecular == 1) {
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        float D = distributionGGX(N, H, roughness);
        float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
        vec3 specBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        specLight += specBRDF * uSunColor * NdotL * shadow * 2.4;

        // Environment specular reflection off metallic domes, towers & spaceship hulls
        vec3 R = reflect(-V, N);
        vec3 envSpec = sampleSkyEnv(R, L);
        vec3 Fenv = fresnelSchlick(NdotV, F0);
        float specStrength = (1.0 - roughness) * (0.28 + 0.65 * metallic);
        specLight += envSpec * Fenv * specStrength;
    }

    // Hemisphere ambient lighting (cool twilight sky above, warm city bounce below)
    vec3 skyAmb = vec3(0.16, 0.22, 0.36);
    vec3 groundAmb = vec3(0.26, 0.16, 0.12);
    vec3 ambient = mix(groundAmb, skyAmb, N.y * 0.5 + 0.5) * albedo * (0.55 - 0.25 * metallic);

    vec3 color = ambient + directLight + specLight;

    // --- Illuminated Skyscraper Windows (on vertical building facades, matTag == 0) ---
    if (matTag == 0 && abs(N.y) < 0.35 && vWorldPos.y > 12.0) {
        // Crisp triplanar horizontal coordinate prevents stretching around cylindrical towers!
        float floorCoord = vWorldPos.y / 6.2;
        float horizPos = (abs(N.x) > abs(N.z)) ? vWorldPos.z : vWorldPos.x;
        float horizCoord = horizPos / 4.4;
        float fx = fract(horizCoord);
        float fy = fract(floorCoord);

        // Clean rectangular window aperture mask
        float inWindow = step(0.20, fx) * step(fx, 0.80) * step(0.28, fy) * step(fy, 0.70);
        vec3 cellId = floor(vec3(horizCoord, floorCoord, (vWorldPos.x + vWorldPos.z) * 0.02));
        float cellRand = hash31(cellId);
        float floorBand = hash31(vec3(floor(floorCoord), floor(vWorldPos.x * 0.015), floor(vWorldPos.z * 0.015)));

        // ~30% of windows illuminated in warm gold, cool cyan, or soft ivory
        float litMask = inWindow * step(0.68, cellRand) * step(0.26, floorBand);
        if (litMask > 0.5) {
            vec3 winCol = (cellRand > 0.89)
                ? vec3(0.45, 0.85, 1.25)     // Cool sci-fi cyan office
                : mix(vec3(1.20, 0.80, 0.38), vec3(1.28, 0.96, 0.68), fract(cellRand * 17.3));
            // HDR window radiance (> 1.0 triggers soft Bloom halos!)
            float intensity = mix(1.3, 2.6, fract(cellRand * 31.7));
            // Windows stand out even brighter on shadowed faces!
            color += winCol * intensity * mix(1.0, 0.45, shadow * NdotL);
        }
    }

    // --- 5. Atmospheric Scattering (Aerial Perspective Distance & Canyon Haze) ---
    if (uEnableAtmosphere == 1) {
        vec3 toFrag = vWorldPos - uCameraPos;
        float dist = length(toFrag);
        vec3 rayDir = toFrag / max(dist, 1e-4);

        // Height-stratified fog: denser golden smog down in the deep city canyon!
        float heightFactor = exp(-max(vWorldPos.y - 35.0, 0.0) * 0.0052);
        float distFog = 1.0 - exp(-dist * (0.00044 + 0.00050 * heightFactor));
        distFog = clamp(distFog, 0.0, 0.95);

        float sunAlign = pow(max(dot(rayDir, L), 0.0), 5.0);
        vec3 coolHaze = vec3(0.24, 0.24, 0.38);
        vec3 warmHaze = vec3(1.02, 0.52, 0.24);
        vec3 fogColor = mix(coolHaze, warmHaze, 0.40 + 0.60 * sunAlign);
        fogColor += vec3(0.24, 0.12, 0.05) * heightFactor * 0.42;

        color = mix(color, fogColor, distFog);
    }

    outColor = vec4(color, 1.0);
}
