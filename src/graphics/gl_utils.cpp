#include <fstream>
#include <iterator>

#include "gl_utils.hpp"

namespace graphics {

static std::string getShaderInfoLog(GLuint id) {
  GLint len = 0;
  glGetShaderiv(id, GL_INFO_LOG_LENGTH, &len);
  if (len <= 0) return {};
  std::string log(len, '\0');
  glGetShaderInfoLog(id, len, nullptr, log.data());
  return log;
}

static std::string getProgramInfoLog(GLuint id) {
  GLint len = 0;
  glGetProgramiv(id, GL_INFO_LOG_LENGTH, &len);
  if (len <= 0) return {};
  std::string log(len, '\0');
  glGetProgramInfoLog(id, len, nullptr, log.data());
  return log;
}

static bool compileShaderInternal(GLenum type, const std::string& path, GLuint& id_out, std::string* err) {
  std::fstream in { path };
  std::string source_string = { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };

  if (source_string.empty()) {
    if (err) {
      *err  = "Failed to load shader source from: ";
      *err += path;
    }
    return false;
  }

  const char* source = source_string.c_str();
  GLuint id = glCreateShader(type);
  glShaderSource(id, 1, &source, nullptr);
  glCompileShader(id);

  GLint ok = 0;
  glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    if (err) {
      *err  = "Shader compilation failed [";
      *err += path;
      *err += "]:\n";
      *err += getShaderInfoLog(id);
    }
    glDeleteShader(id);
    return false;
  }

  id_out = id;
  return true;
}

static bool linkProgramInternal(std::initializer_list<GLuint> shaders, GLuint& id_out, std::string* err) {
  GLuint program = glCreateProgram();
  for (GLuint s : shaders)
    glAttachShader(program, s);
  glLinkProgram(program);

  GLint ok = 0;
  glGetProgramiv(program, GL_LINK_STATUS, &ok);
  if (!ok) {
    if (err) {
      *err  = "Program link failed:\n";
      *err += getProgramInfoLog(program);
    }
    glDeleteProgram(program);
    return false;
  }

  id_out = program;
  return true;
}

bool compileShader(GLenum type, const char* path, Shader& out, std::string* err) {
  GLuint id = 0;
  if (!compileShaderInternal(type, path, id, err))
    return false;
  out = Shader{ id, type, path };
  return true;
}

bool linkProgram(const Shader& vertex, const Shader& fragment, Program& out, std::string* err) {
  GLuint id = 0;
  if (!linkProgramInternal({ vertex.id, fragment.id }, id, err))
    return false;
  out = Program{ id };
  return true;
}

bool linkProgram(const Shader& compute, Program& out, std::string* err) {
  GLuint id = 0;
  if (!linkProgramInternal({ compute.id }, id, err))
    return false;
  out = Program{ id };
  return true;
}

bool reloadShader(Shader& shader, Program& program, std::string* err) {
  GLuint new_shader_id = 0;
  if (!compileShaderInternal(shader.type, shader.path, new_shader_id, err))
    return false;

  GLuint new_program_id = 0;
  if (!linkProgramInternal({ new_shader_id }, new_program_id, err)) {
    glDeleteShader(new_shader_id);
    return false;
  }

  destroy(program);
  destroy(shader);
  shader  = Shader { new_shader_id, shader.type, shader.path };
  program = Program{ new_program_id };
  return true;
}

bool reloadShader(Shader& vertex, Shader& fragment, Program& program, std::string* err) {
  GLuint new_vert_id = 0, new_frag_id = 0;
  if (!compileShaderInternal(vertex.type, vertex.path, new_vert_id, err))
    return false;

  if (!compileShaderInternal(fragment.type, fragment.path, new_frag_id, err)) {
    glDeleteShader(new_vert_id);
    return false;
  }

  GLuint new_program_id = 0;
  if (!linkProgramInternal({ new_vert_id, new_frag_id }, new_program_id, err)) {
    glDeleteShader(new_vert_id);
    glDeleteShader(new_frag_id);
    return false;
  }

  destroy(program);
  destroy(vertex);
  destroy(fragment);
  vertex    = Shader { new_vert_id, vertex.type, vertex.path };
  fragment  = Shader { new_frag_id, fragment.type, fragment.path };
  program   = Program{ new_program_id };
  return true;
}

bool makeBuffer(GLenum target, GLsizeiptr size, const void* data, GLenum usage, Buffer& out) {
  GLuint id = 0;
  glGenBuffers(1, &id);
  if (!id) return false;

  glBindBuffer(target, id);
  glBufferData(target, size, data, usage);

  out = Buffer{ id, target };
  return true;
}

bool makeVao(VertexArray& out) {
  GLuint id = 0;
  glGenVertexArrays(1, &id);
  if (!id) return false;
  out = VertexArray{ id };
  return true;
}

bool makeTexture2D(GLenum target, GLenum format, GLsizei width, GLsizei height, Texture& out) {
  GLuint id = 0;
  glCreateTextures(target, 1, &id);
  if (!id) return false;
  glTextureStorage2D(id, 1, format, width, height);

  glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTextureParameteri(id, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

  out = Texture{ id, target, format };
  return true;
}

bool makeTexture3D(GLenum format, GLsizei width, GLsizei height, GLsizei depth, Texture3D& out) {
  GLuint id = 0;
  glCreateTextures(GL_TEXTURE_3D, 1, &id);
  if (!id) return false;

  glTextureStorage3D(id, 1, format, width, height, depth);

  glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTextureParameteri(id, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

  out = Texture3D{ id, GL_TEXTURE_3D, format };
  return true;
}

bool makeFramebuffer(const Texture& color_attachment, Framebuffer& out) {
  GLuint id = 0;
  glGenFramebuffers(1, &id);
  if (!id) return false;

  glBindFramebuffer(GL_FRAMEBUFFER, id);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_attachment.id, 0);

  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
    glDeleteFramebuffers(1, &id);
    return false;
  }

  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  out = Framebuffer{ id };
  return true;
}

void uploadTexture3D(const Texture3D& tex, const void* data) {
  GLint width, height, depth;
  glGetTextureLevelParameteriv(tex.id, 0, GL_TEXTURE_WIDTH, &width);
  glGetTextureLevelParameteriv(tex.id, 0, GL_TEXTURE_HEIGHT, &height);
  glGetTextureLevelParameteriv(tex.id, 0, GL_TEXTURE_DEPTH, &depth);

  GLenum upload_format = (tex.format == GL_R32F) ? GL_RED : GL_RGBA;
  glTextureSubImage3D(tex.id, 0, 0, 0, 0, width, height, depth, upload_format, GL_FLOAT, data);
}

void destroy(const Shader& s)       { if (s.id) glDeleteShader(s.id); }
void destroy(const Program& p)      { if (p.id) glDeleteProgram(p.id); }
void destroy(const Buffer& b)       { if (b.id) glDeleteBuffers(1, &const_cast<GLuint&>(b.id)); }
void destroy(const VertexArray& a)  { if (a.id) glDeleteVertexArrays(1, &const_cast<GLuint&>(a.id)); }
void destroy(const Texture& t)      { if (t.id) glDeleteTextures(1, &const_cast<GLuint&>(t.id)); }
void destroy(const Texture3D& t)    { if (t.id) glDeleteTextures(1, &const_cast<GLuint&>(t.id)); }
void destroy(const Framebuffer& fb) { if (fb.id) glDeleteFramebuffers(1, &const_cast<GLuint&>(fb.id)); }

}; // namespace graphics
