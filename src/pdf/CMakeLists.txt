# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# PDF document intake (M3.5 DocIn-2; docs/plan.md, "DocIn"): the text
# extractor llmp-pdf, a separate process that reads one PDF on its standard
# input and writes the text of each page on its standard output, so PDFium
# and its decoders (FreeType, OpenJPEG, libjpeg-turbo, lcms2, zlib, brotli,
# ICU) parse untrusted bytes only inside a confined process (Landlock and
# seccomp, platform/confine.h) that the runtime kills when the request is
# cancelled. Built with the `pdf` module of the source lock (D-080).
if(TARGET llmp_pdfium)
  # The extraction itself, also the fuzz entry's (benchmarks/pdf_fuzz.cc).
  add_library(llmp_pdf_text STATIC pdf_text.cc pdf_png.cc)
  target_include_directories(llmp_pdf_text PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_pdf_text PUBLIC llmp_pdfium PRIVATE llmp_warnings)
  add_executable(llmp-pdf llmp_pdf.cc)
  target_link_libraries(llmp-pdf PRIVATE llmp_pdf_text llmp_pdfium llmp_platform llmp_base
                                         llmp_warnings)
endif()
