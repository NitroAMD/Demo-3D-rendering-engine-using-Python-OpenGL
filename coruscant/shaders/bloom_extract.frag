#version 460 core
/*
 * Pass 4a: HDR Bloom Bright-Pass Extraction Shader
 *
 * Isolates pixels brighter than `uThreshold` (spaceship ion engines,
 * illuminated windows, aviation beacons, solar disc) using a soft knee
 * curve so bloom transitions are smooth without harsh banding.
 */

in vec2 vUV;
out vec4 outColor;

uniform sampler2D uHDRTex;
uniform float uThreshold;

void main() {
    vec3 col = texture(uHDRTex, vUV).rgb;
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float knee = 0.35;
    float soft = clamp((luma - uThreshold + knee) / (2.0 * knee), 0.0, 1.0);
    soft = soft * soft;
    float contrib = max(luma - uThreshold, soft * knee) / max(luma, 1e-4);
    outColor = vec4(col * clamp(contrib, 0.0, 2.5), 1.0);
}
