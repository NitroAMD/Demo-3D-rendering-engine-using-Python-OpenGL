#version 460 core
/*
 * Pass 3: Velocity-Buffer Motion Blur Fragment Shader
 *
 * Samples along each pixel's 2D screen-space velocity vector (written by
 * `city.frag` into the RG16F velocity buffer) so fast-moving spaceships
 * glide smoothly across the frame with realistic directional motion blur.
 */

in vec2 vUV;
out vec4 outColor;

uniform sampler2D uSceneTex;
uniform sampler2D uVelocityTex;
uniform int uEnableMotionBlur;
uniform float uBlurScale;
uniform float uWeight;

void main() {
    vec3 base = texture(uSceneTex, vUV).rgb;
    if (uEnableMotionBlur == 0) {
        outColor = vec4(base * uWeight, 1.0);
        return;
    }

    vec2 vel = texture(uVelocityTex, vUV).rg * uBlurScale;
    float speed = length(vel);
    if (speed < 0.0005) {
        outColor = vec4(base * uWeight, 1.0);
        return;
    }

    // Clamp extreme streaks while keeping fast close flybys silky smooth
    vel = vel * min(speed, 0.045) / speed;

    const int SAMPLES = 9;
    vec3 accum = vec3(0.0);
    for (int i = 0; i < SAMPLES; ++i) {
        float t = (float(i) / float(SAMPLES - 1)) - 0.5;
        vec2 sampleUV = clamp(vUV + vel * t, vec2(0.001), vec2(0.999));
        accum += texture(uSceneTex, sampleUV).rgb;
    }
    outColor = vec4((accum / float(SAMPLES)) * uWeight, 1.0);
}
