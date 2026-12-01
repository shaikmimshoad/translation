PPTBuddy translation regression fix

Critical regression fixed:
- Corrected the Bengali Unicode detector. The previous pattern was over-escaped and
  accidentally matched ordinary English letters (including u and hex characters),
  causing most English paragraphs to be skipped before translation.

Formula protection:
- Narrowed formula detection so ordinary English contractions/possessives such as
  "it's" and "gate's" are not mistaken for equations.
- Compact Boolean expressions and equations such as Q = A.B, A+B, and A'B remain
  protected from translation.

Table handling:
- Vector table regions remain preserved to protect cell values, grid lines, and
  alignment. This version does not translate table cells individually.

Layout:
- Retains original slide/page dimensions and artwork; text-box expansion is handled
  separately by the existing renderer.

Important:
- The supplied Chapter-05 PDF is already predominantly Bengali. The program is an
  English-to-Bangla translator, so it will correctly skip Bengali paragraphs in that
  particular file. Test translation with an English-language source PDF.
- Python syntax validation passed. A full NLLB model translation run was not performed
  in this environment.
