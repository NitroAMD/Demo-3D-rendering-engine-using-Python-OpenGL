#version 460 core
/*
 * Fullscreen Triangle Vertex Shader (shared by Sky and Post-Processing passes)
 * Generates a single triangle covering NDC [-1, 1] x [-1, 1] using gl_VertexID
 * without needing any vertex buffer at all!
 */

out vec2 vUV;

void main() {
    vec2 pos[3] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    gl_Position = vec4(pos[gl_VertexID], 0.9999, 1.0);
    vUV = pos[gl_VertexID] * 0.5 + 0.5;
}
