#version 460 core
/*
 * Pass 1: Directional Shadow Map Vertex Shader
 * Transforms every building and spaceship vertex into the Sun's orthographic
 * light-space clip coordinates so OpenGL writes depth into our shadow FBO.
 */

layout(location = 0) in vec3 aPos;

uniform mat4 uLightSpaceMatrix;
uniform mat4 uModel;

void main() {
    gl_Position = uLightSpaceMatrix * uModel * vec4(aPos, 1.0);
}
