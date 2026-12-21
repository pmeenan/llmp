# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The installed layout (D-063) and the Debian package (D-027, D-074), built
# with CPack from the cross profile by `mise run package` (tools/build
# package), which first writes the package's documents into
# build/<preset>/package/doc (tools/llmp_package.py). Paths are relative
# to the package's /usr.
set(package_doc "${PROJECT_BINARY_DIR}/package/doc")
# Directories are 0755 whatever the packager's umask.
set(directory_mode OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
set(CMAKE_INSTALL_DEFAULT_DIRECTORY_PERMISSIONS ${directory_mode})
set(CPACK_INSTALL_DEFAULT_DIRECTORY_PERMISSIONS ${directory_mode})

install(TARGETS llmp RUNTIME DESTINATION bin)
install(TARGETS llmp-runtime RUNTIME DESTINATION libexec/llmp)
install(TARGETS llmp-verify RUNTIME DESTINATION libexec/llmp)
if(TARGET llmp-pdf)
  # The pdf module's confined extractor (DocIn-2), beside the runtime that starts it.
  install(TARGETS llmp-pdf RUNTIME DESTINATION libexec/llmp)
endif()
if(TARGET llmp-mcp)
  # The separate-process Streamable HTTP MCP adapter (D-005).
  install(TARGETS llmp-mcp RUNTIME DESTINATION libexec/llmp)
endif()
install(FILES llmp.service llmp-tailscale-cert.service llmp-tailscale-cert.timer
              llmp-tls-reload.path llmp-tls-reload.service
              llmp-update.service llmp-update.timer
        DESTINATION lib/systemd/system)
install(PROGRAMS certbot-deploy-hook DESTINATION libexec/llmp)
install(PROGRAMS llmp-tailscale-cert DESTINATION libexec/llmp RENAME tailscale-cert)
install(FILES llmp.sysusers DESTINATION lib/sysusers.d RENAME llmp.conf)
install(FILES llmp.tmpfiles DESTINATION lib/tmpfiles.d RENAME llmp.conf)
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" "${PROJECT_SOURCE_DIR}/NOTICE" "${PROJECT_SOURCE_DIR}/CHANGELOG.md"
              "${package_doc}/copyright" "${package_doc}/THIRD-PARTY-NOTICES" "${package_doc}/llmp.spdx.json"
        DESTINATION share/doc/llmp)
install(FILES llmp.example.toml DESTINATION share/doc/llmp/examples RENAME llmp.toml)
install(FILES llmp.1 DESTINATION share/man/man1)
# Minimal default configuration installed as a Debian conffile so dpkg preserves
# user edits across upgrades (M3.11). Full annotated keys live in examples/llmp.toml.
set(default_llmp_toml "${CMAKE_CURRENT_BINARY_DIR}/default-llmp.toml")
# Split SPDX tag names so REUSE does not read the embedded template as a second header.
set(_spdx_prefix "SPDX")
file(WRITE "${default_llmp_toml}"
  "# ${_spdx_prefix}-FileCopyrightText: 2026 llmpalooza contributors\n"
  "# ${_spdx_prefix}-License-Identifier: Apache-2.0\n"
  "#\n"
  "# llmpalooza node configuration (preserved across package upgrades).\n"
  "# See /usr/share/doc/llmp/examples/llmp.toml for all documented keys.\n"
  "\n"
  "schema_version = 2\n")
install(FILES "${default_llmp_toml}" DESTINATION /etc/llmp RENAME llmp.toml
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
if(LLMP_CUDA)
  # cuBLAS (D-076): the SDK's two shared libraries, as the build tree's
  # lib/llmp links them, in the runtime's private directory, which its run
  # path names (src/runtime/CMakeLists.txt). install(FILES) never strips, so
  # they ship unmodified and unstripped, as the EULA's section 2.3 requires;
  # CPACK_STRIP_FILES below strips the installed targets alone.
  install(FILES "${PROJECT_BINARY_DIR}/lib/llmp/libcublas.so.13"
                "${PROJECT_BINARY_DIR}/lib/llmp/libcublasLt.so.13"
          DESTINATION lib/llmp PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
endif()
get_property(ffmpeg_sonames GLOBAL PROPERTY LLMP_FFMPEG_SONAMES)
if(ffmpeg_sonames AND TARGET llmp_ffmpeg)
  # FFmpeg (D-080, the media module): LGPL-2.1-or-later, so its five shared
  # libraries ship as separate files a user can replace, in the same private
  # directory and unmodified like cuBLAS. The build's soname files are links
  # to the versioned files; the package carries a regular file named by each
  # soname (the resolved content), which install(FILES) would not promise.
  get_target_property(ffmpeg_libdir llmp_ffmpeg LLMP_FFMPEG_LIBDIR)
  install(CODE "
    set(destination \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/llmp\")
    file(MAKE_DIRECTORY \"\${destination}\")
    foreach(soname IN ITEMS ${ffmpeg_sonames})
      file(REAL_PATH \"${ffmpeg_libdir}/\${soname}\" real)
      file(COPY_FILE \"\${real}\" \"\${destination}/\${soname}\" ONLY_IF_DIFFERENT)
      file(CHMOD \"\${destination}/\${soname}\" PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
    endforeach()
  ")
endif()

set(CPACK_GENERATOR DEB)
set(CPACK_PACKAGE_NAME llmp)
set(CPACK_PACKAGE_VENDOR "llmpalooza contributors")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "just-in-time LLM inference engine with SSD paging")
string(CONCAT CPACK_PACKAGE_DESCRIPTION
       "llmpalooza keeps the useful parts of many models resident, reclaims the least valuable extents\n"
       "across models when memory is needed, and pages weights and state back from prepared on-disk\n"
       "artifacts on demand. This package holds the node runtime (llmp.service) and the llmp command.")
set(CPACK_PACKAGE_DIRECTORY "${PROJECT_BINARY_DIR}/package")
set(CPACK_PACKAGING_INSTALL_PREFIX /usr)
set(CPACK_STRIP_FILES ON)
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION misc)
set(CPACK_DEBIAN_PACKAGE_PRIORITY optional)
set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "https://github.com/pmeenan/llmp")
# The owner's address (2026-09-24, D-074).
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "Patrick Meenan <pmeenan@llmpalooza.com>")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
set(CPACK_DEBIAN_PACKAGE_CONTROL_EXTRA "${CMAKE_CURRENT_SOURCE_DIR}/debian/conffiles"
                                       "${CMAKE_CURRENT_SOURCE_DIR}/debian/postinst"
                                       "${CMAKE_CURRENT_SOURCE_DIR}/debian/prerm"
                                       "${CMAKE_CURRENT_SOURCE_DIR}/debian/postrm")
set(CPACK_DEBIAN_PACKAGE_CONTROL_STRICT_PERMISSION ON)
# The version, architecture and dependencies come from the build that is
# packaged, at package time (cpack-project.cmake reads control.json).
set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cpack-project.cmake")
set(CPACK_LLMP_CONTROL "${PROJECT_BINARY_DIR}/package/doc/control.json")
set(CPACK_INSTALL_CMAKE_PROJECTS "${PROJECT_BINARY_DIR};llmp;ALL;/")
include(CPack)
