numos_renderer_overlay_script = files('../../../scripts-common/numos_renderer_overlay.py')
numos_renderer_overlay_headers = include_directories('.')

numos_renderer_overlay_source = configure_file(
  input: files('../../../submodules/numos/src/renderer.cpp', 'renderer.cpp.patch'),
  output: 'renderer.cpp',
  command: [python_interpreter, numos_renderer_overlay_script, '@INPUT0@', '@INPUT1@', '@OUTPUT@'],
)

subdir('numos')
