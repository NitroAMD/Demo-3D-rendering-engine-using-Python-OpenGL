#version 460 core
/*
 * Pass 5: Bloom Composite + ACES Filmic Tone Mapping + Gamma Correction
 *
 * Combines the HDR scene radiance with the blurred Bloom glow, maps unbounded
 * HDR values into [0, 1] using the cinematic ACES Filmic curve (Krzysztof
 * Narkowicz fit), applies a subtle anamorphic vignette, and encodes sRGB gamma.
 */

in vec2 vUV;
out vec4 outColor;

uniform sampler2D uHDRTex;
uniform sampler2D uBloomTex;
uniform int uEnableBloom;
uniform int uEnableTonemap;
uniform float uExposure;
uniform float uBloomIntensity;

vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 hdr = texture(uHDRTex, vUV).rgb;
    if (uEnableBloom == 1) {
        hdr += texture(uBloomTex, vUV).rgb * uBloomIntensity;
    }

    hdr *= uExposure;

    vec3 mapped;
    if (uEnableTonemap == 1) {
        mapped = acesFilmic(hdr);
        // Subtle cinematic anamorphic edge vignette
        vec2 centered = vUV * 2.0 - 1.0;
        float vig = 1.0 - dot(centered * vec2(0.45, 0.65), centered * vec2(0.45, 0.65)) * 0.28;
        mapped *= clamp(vig, 0.72, 1.0);
    } else {
        // Naive linear clamp (shows blown-out highlights vs ACES Filmic!)
        mapped = clamp(hdr, 0.0, 1.0);
    }

    // Linear -> sRGB gamma encoding
    vec3 srgb = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));
    outColor = vec4(srgb, 1.0);
}
