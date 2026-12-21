#version 460 core
/*
 * Pass 4b: Separable 9-Tap Gaussian Blur (Horizontal / Vertical ping-pong)
 *
 * Running a 1D horizontal blur followed by a 1D vertical blur computes a true
 * 2D Gaussian bloom halo in O(N) texture taps instead of O(N^2)!
 */

in vec2 vUV;
out vec4 outColor;

uniform sampler2D uImage;
uniform vec2 uDirection; // (1/w, 0) for horizontal pass, (0, 1/h) for vertical pass

void main() {
    const float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 result = texture(uImage, vUV).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = uDirection * float(i) * 1.65;
        result += texture(uImage, clamp(vUV + off, vec2(0.001), vec2(0.999))).rgb * weights[i];
        result += texture(uImage, clamp(vUV - off, vec2(0.001), vec2(0.999))).rgb * weights[i];
    }
    outColor = vec4(result, 1.0);
}
