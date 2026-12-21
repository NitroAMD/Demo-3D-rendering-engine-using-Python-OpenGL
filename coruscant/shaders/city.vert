#version 460 core
/*
 * Pass 2b: Main 3D Scene Vertex Shader (City + Spaceships)
 *
 * Computes:
 *   - World-space position & normal for PBR specular reflections & procedural noise
 *   - Light-space position for Shadow Mapping
 *   - Current AND previous clip-space positions so the fragment shader can output
 *     exact per-pixel 2D velocity vectors for Motion Blur!
 */

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec3 aMaterial; // (metallic, roughness, material_tag)

uniform mat4 uModel;
uniform mat4 uPrevModel;
uniform mat4 uViewProj;
uniform mat4 uPrevViewProj;
uniform mat4 uLightSpaceMatrix;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec3 vMaterial;
out vec4 vLightSpacePos;
out vec4 vCurrClip;
out vec4 vPrevClip;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vec4 prevWorldPos = uPrevModel * vec4(aPos, 1.0);

    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(transpose(inverse(uModel))) * aNormal);
    vColor = aColor;
    vMaterial = aMaterial;
    vLightSpacePos = uLightSpaceMatrix * worldPos;

    vCurrClip = uViewProj * worldPos;
    vPrevClip = uPrevViewProj * prevWorldPos;
    gl_Position = vCurrClip;
}
