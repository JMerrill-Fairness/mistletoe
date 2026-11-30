import unittest

from mistletoe import Document, markdown
from mistletoe.contrib.mathjax import MathJaxRenderer


class TestOverlap(unittest.TestCase):
    # The autolink takes what would be the emphasis' closer (CommonMark 0.30,
    # example 479). The core tokens pass over autolinks, so no emphasis forms,
    # and the tokens before the link stay.
    def test_tokens_inside_a_losing_token_stay(self):
        link = '<a href="http://x.org*">http://x.org*</a>'
        for source, html in [
            ('*a\\\nb <http://x.org*>', '*a<br />\nb ' + link),
            ('*a `c` <http://x.org*>', '*a <code>c</code> ' + link),
            ('*a \\* b <http://x.org*>', '*a * b ' + link),
            ('~~x *a `c` <http://x.org*> y~~',
             '<del>x *a <code>c</code> ' + link + ' y</del>'),
        ]:
            with self.subTest(source=source):
                self.assertEqual(markdown(source + '\n'),
                                 '<p>{}</p>\n'.format(html))

    def test_tokens_inside_a_token_that_loses_to_math_stay(self):
        # The core tokens do not pass over math, so the emphasis takes the * in
        # it as a closer, overlaps it and loses. The tokens inside the emphasis
        # that end where the math starts or before it stay, at the top of the
        # paragraph and inside a strikethrough; a code span that runs into the
        # math goes with the emphasis, and its text stays.
        for source, html in [
            ('*a\\\nb $x*$', '*a<br />\nb \\(x*\\)'),
            ('*a `c` $x*$', '*a <code>c</code> \\(x*\\)'),
            ('*a `c`$x*$', '*a <code>c</code>\\(x*\\)'),
            ('*a \\* b $x*$', '*a * b \\(x*\\)'),
            ('*a `c $x` y*$', '*a `c \\(x` y*\\)'),
            ('~~x *a `c` $y*$ z~~', '<del>x *a <code>c</code> \\(y*\\) z</del>'),
            ('~~x *a `c`$y*$ z~~', '<del>x *a <code>c</code>\\(y*\\) z</del>'),
            ('~~w *a `c $x` y*$ z~~', '<del>w *a `c \\(x` y*\\) z</del>'),
        ]:
            with self.subTest(source=source):
                with MathJaxRenderer() as renderer:
                    self.assertEqual(renderer.render(Document(source + '\n')),
                                     '<p>{}</p>\n'.format(html) + renderer.mathjax_src)

    def test_the_first_of_two_overlapping_tokens_of_one_precedence_stays(self):
        # A code span and math have the same precedence, so the code span,
        # which starts first, stays and the math is text: at the top of the
        # paragraph and inside an emphasis.
        for source, html in [
            ('`c $x` y$', '<code>c $x</code> y$'),
            ('*w `c $x` y$ z*', '<em>w <code>c $x</code> y$ z</em>'),
        ]:
            with self.subTest(source=source):
                with MathJaxRenderer() as renderer:
                    self.assertEqual(renderer.render(Document(source + '\n')),
                                     '<p>{}</p>\n'.format(html) + renderer.mathjax_src)
