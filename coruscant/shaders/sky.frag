#version 460 core
/*
 * Pass 2a: Procedural Sky Dome + Atmospheric Scattering + FBM Clouds
 *
 * Demonstrates two core GLSL effects:
 *   1. Atmospheric scattering (Rayleigh zenith-to-horizon gradient + Mie sun halo)
 *   2. Procedural noise (5-octave FBM drifting volumetric cloud deck lit by sunset)
 */

in vec2 vUV;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity;

uniform mat4 uInvViewProj;
uniform vec3 uCameraPos;
uniform vec3 uSunDir;
uniform float uTime;
uniform int uEnableAtmosphere;
uniform int uEnableNoise;

// Hash-based 2D value noise for procedural clouds
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float val = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; ++i) {
        val += amp * valueNoise(p);
        p = rot * p * 2.07 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return val;
}

void main() {
    // Reconstruct world-space view ray for this pixel
    vec2 ndc = vUV * 2.0 - 1.0;
    vec4 worldFar = uInvViewProj * vec4(ndc, 1.0, 1.0);
    vec3 rayDir = normalize(worldFar.xyz / worldFar.w - uCameraPos);
    vec3 sunDir = normalize(uSunDir);

    if (uEnableAtmosphere == 0) {
        outColor = vec4(0.06, 0.08, 0.13, 1.0);
        outVelocity = vec2(0.0);
        return;
    }

    // --- 1. Atmospheric Scattering (Rayleigh + Mie approximation) ---
    float elev = clamp(rayDir.y, -0.15, 1.0);
    float horizonT = pow(1.0 - clamp(elev, 0.0, 1.0), 3.2);

    vec3 zenithCol  = vec3(0.04, 0.08, 0.22);   // Deep upper-atmosphere twilight indigo
    vec3 midSkyCol  = vec3(0.22, 0.30, 0.52);   // Cool blue-violet mid-sky
    vec3 horizonCol = vec3(1.18, 0.58, 0.28);   // Warm Coruscant golden-amber dusk haze
    vec3 underHaze  = vec3(0.32, 0.22, 0.24);   // Lower canyon smog bounce

    vec3 sky = mix(zenithCol, midSkyCol, smoothstep(0.55, 0.08, elev));
    sky = mix(sky, horizonCol, horizonT);
    if (elev < 0.0) {
        sky = mix(horizonCol * 0.72, underHaze, clamp(-elev * 5.0, 0.0, 1.0));
    }

    // Forward Mie scattering aureole & solar disc (HDR > 1.0 for subtle sun bloom!)
    float sunCos = max(dot(rayDir, sunDir), 0.0);
    float mieGlow = pow(sunCos, 8.0) * 0.45 + pow(sunCos, 64.0) * 1.15;
    float sunDisc = smoothstep(0.9988, 0.9997, sunCos) * 8.5;
    sky += vec3(1.0, 0.68, 0.38) * mieGlow;
    sky += vec3(1.0, 0.90, 0.72) * sunDisc;

    // --- 2. Procedural Noise Cloud Deck ---
    if (uEnableNoise == 1 && rayDir.y > 0.015) {
        // Project ray onto an elevated horizontal cloud plane
        vec2 cloudUV = rayDir.xz / (rayDir.y + 0.16) * 0.55;
        cloudUV += vec2(uTime * 0.012, uTime * 0.008);

        float n1 = fbm(cloudUV * 2.2);
        float n2 = fbm(cloudUV * 5.4 - vec2(uTime * 0.02, 0.0));
        float density = smoothstep(0.46, 0.80, n1 * 0.72 + n2 * 0.28);
        // Fade clouds smoothly near the horizon to blend into scattering haze
        density *= smoothstep(0.015, 0.16, rayDir.y) * smoothstep(0.92, 0.25, rayDir.y);

        // Silver-lining sun illumination on cloud rims
        vec3 cloudLit = mix(vec3(0.42, 0.36, 0.48), vec3(1.45, 0.82, 0.48), pow(sunCos, 3.0) * 0.75 + 0.25);
        vec3 cloudShadow = vec3(0.14, 0.14, 0.24);
        vec3 cloudCol = mix(cloudShadow, cloudLit, smoothstep(0.25, 0.78, n2));

        sky = mix(sky, cloudCol, density * 0.72);
    }

    outColor = vec4(sky, 1.0);
    outVelocity = vec2(0.0);
}
