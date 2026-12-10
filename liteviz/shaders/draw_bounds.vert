#version 430 core
layout(location=0) in vec3 position;
uniform mat4 clipFromUnit;
void main(){gl_Position=clipFromUnit*vec4(position,1.0);}
