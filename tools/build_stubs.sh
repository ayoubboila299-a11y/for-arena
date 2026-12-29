#!/bin/bash
# rebuild EGL/GLES stub libs for mediapipe in sandbox (apt is blocked)
mkdir -p /tmp/stublibs
cp /tmp/work_sisi/stublibs_backup/stubs.c /tmp/stublibs/ 2>/dev/null || true
gcc -shared -fPIC -o /tmp/stublibs/libGLESv2.so.2 /tmp/stublibs/stubs.c -Wl,-soname,libGLESv2.so.2
gcc -shared -fPIC -o /tmp/stublibs/libEGL.so.1 /tmp/stublibs/stubs.c -Wl,-soname,libEGL.so.1
echo stubs rebuilt
