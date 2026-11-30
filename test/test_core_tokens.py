import ast
import inspect
import operator
import re
import types
from contextlib import ExitStack
from html import unescape
from unittest import TestCase
from unittest.mock import patch
from mistletoe import Document, block_token, block_tokenizer, core_tokens, markdown, span_token
from mistletoe.core_tokens import (MatchObj, Delimiter, find_core_tokens, follows, shift_whitespace,
        is_control_char, deactivate_delimiters, preceded_by, succeeded_by,
        find_link_image)
from mistletoe.html_renderer import HtmlRenderer


SEQUENCES = (str, list, tuple)
COMPARE = {'Eq': operator.eq, 'NotEq': operator.ne, 'Lt': operator.lt,
           'LtE': operator.le, 'Gt': operator.gt, 'GtE': operator.ge,
           'Is': operator.is_, 'IsNot': operator.is_not,
           'In': lambda a, b: a in b, 'NotIn': lambda a, b: a not in b}


def size(value):
    return len(value) if isinstance(value, SEQUENCES) else 0


def popped(items, args):
    # list.pop moves the items after the one it takes; `items` has lost it.
    at = operator.index(args[0]) % (len(items) + 1) if args else len(items)
    return len(items) - at + 1


# What each built-in that the rewritten code calls while rendering costs: the most
# elements it can read, copy or move, given its receiver r, its arguments a
# and its result x. A built-in missing here stops the count with a KeyError
# that names it.
PRICES = {
    len: lambda r, a, x: 1, ord: lambda r, a, x: 1, hasattr: lambda r, a, x: 1,
    iter: lambda r, a, x: 1, next: lambda r, a, x: 1, range: lambda r, a, x: 1,
    enumerate: lambda r, a, x: 1,
    # A sort makes at most n log n comparisons.
    sorted: lambda r, a, x: len(x) * max(1, len(x).bit_length()),
    (list, 'append'): lambda r, a, x: 1,
    (list, 'pop'): lambda r, a, x: popped(r, a),
    (list, 'remove'): lambda r, a, x: len(r) + 1,
    (str, 'strip'): lambda r, a, x: len(r),
    (str, 'split'): lambda r, a, x: len(r),
    (str, 'casefold'): lambda r, a, x: len(r),
    (str, 'startswith'): lambda r, a, x: max(map(len, a[0] if isinstance(a[0], tuple) else [a[0]])),
    (str, 'join'): lambda r, a, x: len(x),
    (dict, 'get'): lambda r, a, x: max(1, size(a[0])),
    (dict, 'fromkeys'): lambda r, a, x: len(x),
    isinstance: lambda r, a, x: 1,
    (str, 'lstrip'): lambda r, a, x: len(r),
    (str, 'count'): lambda r, a, x: len(r),
    (str, 'find'): lambda r, a, x: x + len(a[0]) if x >= 0 else len(r),
    # A function of the standard library is priced like a built-in.
    unescape: lambda r, a, x: len(a[0]) + len(x),
    (re.Match, 'start'): lambda r, a, x: 1,
    (re.Match, 'end'): lambda r, a, x: 1,
    (re.Match, 'group'): lambda r, a, x: size(x),
    # A search or match reads from where it starts to the end of its match, or
    # of the string when there is none; finditer's are counted as they run.
    (re.Pattern, 'search'): lambda r, a, x: (x.end() if x else len(a[0])) - (a[1] if a[1:] else 0),
    (re.Pattern, 'match'): lambda r, a, x: (x.end() if x else len(a[0])) - (a[1] if a[1:] else 0),
    (re.Pattern, 'finditer'): lambda r, a, x: 0,
    (re.Pattern, 'sub'): lambda r, a, x: len(a[1]) + len(x),
    # What the span tokenizer and the span tokens call, for test_span_token.
    setattr: lambda r, a, x: 1,
    getattr: lambda r, a, x: 1,
    # any is given generators, whose items are counted as they run.
    any: lambda r, a, x: 1,
    (str, 'replace'): lambda r, a, x: len(r) + len(x),
    (str, 'isspace'): lambda r, a, x: len(r),
    # list.insert moves the items after where it puts its item.
    (list, 'insert'): lambda r, a, x: len(r) - min(operator.index(a[0]) % len(r), len(r) - 1),
}


class Work:
    """The operations the rewritten core_tokens reports, counted."""

    def __init__(self, codes, classes):
        self.codes = codes
        self.classes = classes
        self.count = 0

    def step(self):
        self.count += 1

    def sliced(self, value, index):
        # A slice copies what it returns, unless that is the value itself.
        result = value[index]
        self.count += 0 if result is value else len(result)
        return result

    def built(self, value):
        self.count += size(value)
        return value

    def compare(self, left, op, right):
        if op in ('In', 'NotIn'):
            # A set or dict hashes the item; a sequence is searched in full.
            self.count += max(1, size(left)) if isinstance(right, (set, frozenset, dict)) else len(right)
        elif op not in ('Is', 'IsNot') and isinstance(left, SEQUENCES) and isinstance(right, SEQUENCES):
            self.count += min(len(left), len(right))
        return COMPARE[op](left, right)

    def delete(self, items, index):
        # del removes the items it names and moves the ones after them.
        span = range(*index.indices(len(items))) if isinstance(index, slice) else [index % len(items)]
        self.count += len(items) - span[0] if span else 0
        del items[index]

    def assign(self, items, index, value):
        # A slice assignment writes its new items and moves the ones after it.
        value = list(value)
        self.count += len(items) - index.indices(len(items))[0] + len(value)
        items[index] = value

    def number(self, value):
        return operator.index(value)

    def each(self, iterable):
        for item in iterable:
            self.count += 1
            yield item

    def unpacked(self, iterable):
        # Unpacking each item with * copies its elements.
        for item in iterable:
            self.count += size(item)
            yield item

    def spread(self, iterable):
        # A * in a list, tuple or call copies the elements it unpacks.
        items = list(iterable)
        self.count += len(items)
        return items

    def searched(self, matches, string, pos=0):
        for match in matches:
            self.count += match.end() - pos
            pos = match.end()
            yield match
        self.count += len(string) - pos

    def call(self, function, *args, **kwargs):
        result = function(*args, **kwargs)
        code = getattr(getattr(function, '__func__', function), '__code__', None)
        if code in self.codes or function in self.classes:
            # Rewritten Python code: its own statements are counted.
            self.count += 1
            return result
        receiver = getattr(function, '__self__', None)
        # A method is priced by the type it belongs to: the receiver's type, or
        # the receiver itself for a class method such as dict.fromkeys.
        key = function if receiver is None or isinstance(receiver, types.ModuleType) \
            else (receiver if isinstance(receiver, type) else type(receiver), function.__name__)
        self.count += PRICES[key](receiver, args, result)
        return self.searched(result, *args) if key == (re.Pattern, 'finditer') else result


def at(node, new):
    # On the first line of `node` only: CPython puts an attribute's load on
    # its last line, and the rewritten code must report the lines it did.
    new.lineno = new.end_lineno = node.lineno
    new.col_offset = new.end_col_offset = node.col_offset
    return new


def hook(name, node, *args):
    function = at(node, ast.Attribute(at(node, ast.Name('_work', ast.Load())), name, ast.Load()))
    return at(node, ast.Call(function, list(args), []))


def as_slice(node):
    parts = [part or at(node, ast.Constant(None)) for part in (node.lower, node.upper, node.step)]
    return at(node, ast.Call(at(node, ast.Name('slice', ast.Load())), parts, []))


def runs(node, index, statement):
    # A docstring, a global and a nonlocal compile to no instructions.
    docstring = index == 0 and isinstance(node, ast.FunctionDef) and isinstance(statement, ast.Expr) \
        and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
    return not (docstring or isinstance(statement, (ast.Global, ast.Nonlocal)))


class Priced(ast.NodeTransformer):
    """Rewrite core_tokens so that each statement that runs, and each
    operation in it, reports to `_work`."""

    def generic_visit(self, node):
        super().generic_visit(node)
        for field, value in ast.iter_fields(node):
            if value and isinstance(value, list) and isinstance(value[0], ast.stmt) \
                    and not isinstance(node, (ast.Module, ast.ClassDef)):
                setattr(node, field, [s for index, statement in enumerate(value) for s in (
                    [at(statement, ast.Expr(hook('step', statement))), statement]
                    if runs(node, index, statement) else [statement])])
        return node

    def visit_Starred(self, node):
        if isinstance(node.ctx, ast.Store):
            return self.generic_visit(node)
        node.value = hook('spread', node.value, self.visit(node.value))
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if isinstance(node.slice, ast.Slice) and isinstance(node.ctx, ast.Load):
            return hook('sliced', node, node.value, as_slice(node.slice))
        return node

    def visit_For(self, node):
        self.generic_visit(node)
        if any(isinstance(n, ast.Starred) for n in ast.walk(node.target)):
            node.iter = hook('unpacked', node.iter, node.iter)
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if any(isinstance(n, ast.Starred) for target in node.targets for n in ast.walk(target)):
            node.value = hook('built', node.value, node.value)
        stored = [t for t in node.targets if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Slice)]
        if not stored:
            return node
        assert node.targets == stored[:1], 'no price for assigning a slice among other targets'
        return at(node, ast.Expr(hook('assign', node, stored[0].value, as_slice(stored[0].slice), node.value)))

    def visit_Delete(self, node):
        self.generic_visit(node)
        return [ast.copy_location(ast.Delete([target]), node) if not isinstance(target, ast.Subscript)
                else at(node, ast.Expr(hook('delete', node, target.value, as_slice(target.slice)
                                            if isinstance(target.slice, ast.Slice) else target.slice)))
                for target in node.targets]

    def visit_Compare(self, node):
        self.generic_visit(node)
        assert len(node.ops) == 1, 'no price for a chained comparison'
        return hook('compare', node, node.left, at(node, ast.Constant(type(node.ops[0]).__name__)),
                    node.comparators[0])

    def visit_BinOp(self, node):
        self.generic_visit(node)
        return hook('built', node, node)

    visit_JoinedStr = visit_BinOp

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        assert not isinstance(getattr(node.target, 'slice', None), ast.Slice), 'no price for this assignment'
        node.value = hook('number', node.value, node.value)
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        starred = any(isinstance(n, ast.Starred) for n in ast.walk(node.target))
        node.iter = hook('unpacked' if starred else 'each', node.iter, node.iter)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'globals':
            # globals() reads the frame it is called from; its statement's step counts it.
            return node
        call = hook('call', node, node.func, *node.args)
        call.keywords = node.keywords
        return call


def work_of(source, *more):
    """The operations that core_tokens, and each class or function in `more`,
    perform to render `source`: one for each of their statements that runs, and for each
    operation in them whose cost grows with its operands, the most elements
    that operation can read, copy or move, whether in Python or in C."""
    priced, functions, classes = {}, [], set()
    for unit in (core_tokens, *more):
        module = inspect.getmodule(unit)
        tree = ast.parse(inspect.getsource(module))
        if unit is not module:
            tree.body = [node for node in tree.body if getattr(node, 'name', None) == unit.__name__]
        todo = [compile(ast.fix_missing_locations(Priced().visit(tree)), module.__file__, 'exec')]
        while todo:
            for const in todo.pop().co_consts:
                if isinstance(const, types.CodeType):
                    priced[const.co_filename, const.co_name, const.co_firstlineno] = const
                    todo.append(const)
        owned = [value for value in vars(unit).values()
                 if getattr(value, '__module__', None) == module.__name__] if unit is module else [unit]
        classes |= {value for value in owned if isinstance(value, type)}
        # Methods include class and static methods, through their functions.
        functions += [function for value in owned
                      for f in (vars(value).values() if isinstance(value, type) else [value])
                      for function in [getattr(f, '__func__', f)] if isinstance(function, types.FunctionType)]
    originals = [f.__code__ for f in functions]
    work = Work(set(priced.values()), classes)
    try:
        for f, code in zip(functions, originals):
            f.__code__ = priced[code.co_filename, code.co_name, code.co_firstlineno]
        with ExitStack() as stack:
            for module in {inspect.getmodule(unit) for unit in (core_tokens, *more)}:
                stack.enter_context(patch.object(module, '_work', work, create=True))
            markdown(source)
    finally:
        for f, code in zip(functions, originals):
            f.__code__ = code
    return work.count


class Code(span_token.InlineCode):
    pass


class CodeExtraRenderer(HtmlRenderer):
    """Renders inline code through an extra InlineCode subclass, which
    add_token places before CoreTokens."""

    def __init__(self):
        super().__init__(Code)
        span_token.remove_token(span_token.InlineCode)

    def render_code(self, token):
        return self.render_inline_code(token)


class TestCoreTokens(TestCase):
    def setUp(self):
        # Code spans that a broken test here leaves must not reach the next test.
        self.addCleanup(setattr, core_tokens, '_code_matches_source', None)
        self.addCleanup(setattr, core_tokens, '_code_matches', [])

    def test_balanced_brackets_take_linear_work(self):
        # Doubling the brackets doubles the work; a quadratic parse would
        # quadruple it.
        for reference in ('', '\n\n[ref]: /url\n'):
            with self.subTest(reference=bool(reference)):
                small, large = (work_of('[' * n + ']' * n + reference)
                                for n in (1000, 2000))
                self.assertLess(large, 3 * small)
                source = '[' * 31000 + ']' * 31000
                self.assertEqual(markdown(source + reference),
                                 '<p>{}</p>\n'.format(source))

    def test_links_after_unclosed_openers_take_linear_work(self):
        # Every link sets the `[` openers before it inactive, and those stay
        # in the list beside `![` openers and emphasis runs. Going over all of
        # them again for every link would quadruple the work as `n` doubles.
        # Each link also has an unclosed opener of its own just before it.
        # The links are shortcut references, which read nothing after their
        # closing bracket: an inline link reads its destination from a copy of
        # the rest of the string, a separate defect.
        n = 1000
        definition = '\n\n[a]: b\n'
        for before in ('[', '![', '* '):
            with self.subTest(before=before):
                small, large = (
                    work_of('a ' + before * size + (' ' + before + '[a]') * size + definition)
                    for size in (n, 2 * n))
                self.assertLess(large, 3 * small)
                self.assertEqual(
                    markdown('a ' + before * n + (' ' + before + '[a]') * n + definition),
                    '<p>a {}{}</p>\n'.format(
                        before * n, (' ' + before + '<a href="b">a</a>') * n),
                )

    def test_links_take_linear_work(self):
        # A link's destination, title and label are read where they stand in
        # the string. Copying the rest of the string for each link would
        # quadruple the work as `n` doubles.
        n = 1000
        reference = '\n\n[b]: /u\n'
        for link, html in (('[a](b)', '<a href="b">a</a>'),
                           ('[a](<b>)', '<a href="b">a</a>'),
                           ('[a](b "t")', '<a href="b" title="t">a</a>'),
                           ('[a][b]', '<a href="/u">a</a>')):
            with self.subTest(link=link):
                small, large = (work_of(link * size + reference)
                                for size in (n, 2 * n))
                self.assertLess(large, 3 * small)
                self.assertEqual(markdown(link * n + reference),
                                 '<p>{}</p>\n'.format(html * n))

    def test_link_reference_definitions_take_linear_work(self):
        # The same for the label, destination and title of each definition,
        # which is read from the string of the whole run of definitions.
        n = 1000
        for definition, attributes in (('[a]: b\n', 'href="b"'),
                                       ('[a]: <b> "t"\n', 'href="b" title="t"'),
                                       ("[a]:\n  b\n  'c'\n", 'href="b" title="c"')):
            with self.subTest(definition=definition):
                # Footnote reads definitions; FileWrapper, EscapeSequence and
                # block_token._blank are the other code it calls.
                small, large = (work_of(definition * size + '\n[a]\n', block_token.Footnote,
                                        block_tokenizer.FileWrapper, span_token.EscapeSequence,
                                        block_token._blank)
                                for size in (n, 2 * n))
                self.assertLess(large, 3 * small)
                self.assertEqual(markdown(definition * n + '\n[a]\n'),
                                 '<p><a {}>a</a></p>\n'.format(attributes))

    def test_closing_brackets_after_emphasis_take_linear_work(self):
        # A closing bracket looks for the nearest opener. Going back over the
        # emphasis delimiters after it, for every closing bracket, would
        # quadruple the work as `n` doubles: with no opener at all, with one
        # below every delimiter, and with one before each.
        n = 1000
        for start, run in (('a ', '* '), ('a [ ', '* '), ('a ', '[ * ')):
            with self.subTest(start=start, run=run):
                small, large = (work_of(start + run * size + ']' * size)
                                for size in (n, 2 * n))
                self.assertLess(large, 3 * small)
                source = start + run * n + ']' * n
                self.assertEqual(markdown(source), '<p>{}</p>\n'.format(source))

    def test_emphasis_around_openers_that_make_no_link(self):
        # Openers that close no link are left out of emphasis processing, as
        # if they had been taken out of the list when their bracket closed.
        self.assertEqual(markdown('_a[]__*a]_'), '<p><em>a[]__*a]</em></p>\n')
        # The rule of three reads whole runs (CommonMark 6.2, rule 9), as
        # markdown-it does here.
        self.assertEqual(markdown('**[****]a*_'),
                         '<p>**[***<em>]a</em>_</p>\n')
        # Openers set inactive by a link are left out too.
        self.assertEqual(markdown('*a**[[a]](u)*a**a*\n\n[a]: /u\n'),
                         '<p><em>a</em>*[<a href="/u">a</a>](u)<em>a**a</em></p>\n')

    def test_reference_links_with_nested_brackets(self):
        source = '[ref] [[ref]] [a][ref] [ref][]\n\n[ref]: /url\n'
        self.assertEqual(
            markdown(source),
            '<p><a href="/url">ref</a> [<a href="/url">ref</a>] '
            '<a href="/url">a</a> <a href="/url">ref</a></p>\n',
        )

    def test_links_set_every_earlier_link_opener_inactive(self):
        # Both openers below the link, not only the nearest.
        self.assertEqual(
            markdown('[a [x [b](c) ] ](d)'),
            '<p>[a [x <a href="c">b</a> ] ](d)</p>\n',
        )
        # `[x` came after the first link and is set inactive by the second.
        self.assertEqual(
            markdown('[a [b](c) [x [d](e) ](f)'),
            '<p>[a <a href="c">b</a> [x <a href="e">d</a> ](f)</p>\n',
        )
        # An image opener stays active under links.
        self.assertEqual(
            markdown('![a [b](c) [d](e)](f)'),
            '<p><img src="f" alt="a b d" /></p>\n',
        )

    def test_code_spans_inside_and_after_links(self):
        self.assertEqual(
            markdown('[a `inside`](url) `after`'),
            '<p><a href="url">a <code>inside</code></a> <code>after</code></p>\n',
        )
        self.assertEqual(
            markdown('[x](url`skip`) `after`'),
            '<p><a href="url%60skip%60">x</a> <code>after</code></p>\n',
        )
        self.assertEqual(
            markdown('[x](u`v) `good`'),
            '<p><a href="u%60v">x</a> <code>good</code></p>\n',
        )

    def test_image_opens_only_at_an_adjacent_bang(self):
        for source, html in [
            ('!\\~[t](u)', '!~<a href="u">t</a>'),
            ('!`c`[t](u)', '!<code>c</code><a href="u">t</a>'),
            ('a!\\\n[t](u)', 'a!<br />\n<a href="u">t</a>'),
            ('!][t](u)', '!]<a href="u">t</a>'),
            ('![a](b)', '<img src="b" alt="a" />'),
        ]:
            with self.subTest(source=source):
                self.assertEqual(markdown(source + '\n'),
                                 '<p>{}</p>\n'.format(html))

    def test_code_spans_do_not_outlive_a_render_without_inline_code(self):
        class NoInlineCode(HtmlRenderer):
            def __init__(self):
                super().__init__()
                span_token.remove_token(span_token.InlineCode)

        with NoInlineCode() as renderer:
            self.assertEqual(renderer.render(Document('`stale code` here\n')),
                             '<p>`stale code` here</p>\n')
        self.assertEqual(markdown('plain text that is long enough\n'),
                         '<p>plain text that is long enough</p>\n')

    def test_a_direct_call_leaves_no_code_spans_for_the_next_render(self):
        find_core_tokens('`direct` call', None)
        self.assertEqual(markdown('plain text that is long enough\n'),
                         '<p>plain text that is long enough</p>\n')

    def test_an_inline_code_extra_finds_the_spans_of_its_own_string(self):
        with CodeExtraRenderer() as renderer:
            self.assertEqual(
                renderer.render(Document('`one` x\n\nplain text that is long enough\n')),
                '<p><code>one</code> x</p>\n<p>plain text that is long enough</p>\n',
            )

    def test_an_inline_code_extra_reads_no_scan_of_another_document(self):
        # The same paragraph scans differently under another document's
        # link definitions.
        paragraph = '[x][a`b] `c`\n'
        with CodeExtraRenderer() as renderer:
            alone = renderer.render(Document(paragraph))
        with CodeExtraRenderer() as renderer:
            renderer.render(Document(paragraph + '\n[a`b]: /u\n'))
            self.assertEqual(renderer.render(Document(paragraph)), alone)

    def test_each_string_is_scanned_once(self):
        with patch.object(core_tokens, 'find_core_tokens',
                          wraps=core_tokens.find_core_tokens) as scan:
            markdown('`a` *b*\n\n`c`\n')
        self.assertEqual(scan.call_count, 2)

    def test_code_spans_are_found_without_core_tokens(self):
        class NoCoreTokens(HtmlRenderer):
            def __init__(self):
                super().__init__()
                span_token.remove_token(span_token.CoreTokens)

        find_core_tokens('`direct` call', None)
        with NoCoreTokens() as renderer:
            self.assertEqual(renderer.render(Document('plain text that is long enough\n')),
                             '<p>plain text that is long enough</p>\n')
            self.assertEqual(renderer.render(Document('`one` *x*\n\n`one` *x*\n')),
                             '<p><code>one</code> *x*</p>\n<p><code>one</code> *x*</p>\n')

    def test_emphasis_takes_linear_work(self):
        # A linear parse doubles the work when n doubles. Copying or shifting the
        # delimiters still to come at every closer, copying each match's text, or
        # searching below a closer's openers bottom makes it grow faster; on these
        # inputs, 3.0 to 3.5 times.
        cases = [
            ('closers below no opener of theirs', lambda n: '*a ' * n + 'b_ ' * n, 100),
            ('pairs', lambda n: '*a* ' * n, 250),
            ('strong pairs', lambda n: '**a** ' * n, 250),
            ('nested', lambda n: '*a ' * n + 'b' + ' a*' * n, 100),
            ('closers', lambda n: 'a* ' * n, 250),
            ('pairs after openers', lambda n: '*a ' * n + '*b* ' * n, 250),
            ('pairs in a link', lambda n: '[' + '*a* ' * n + '](b)', 250),
        ]
        for name, shape, n in cases:
            with self.subTest(name):
                small, large = (work_of(shape(size)) for size in (n, 2 * n))
                self.assertLess(large, 2.5 * small)

    def test_nested_image_texts_are_not_copied(self):
        # Each image's text holds every image inside it, so copying it when the match
        # is made grows with the text times the depth squared, and the work for twice
        # the depth more than triples. The destination and label scans, which grow with
        # the depth squared alone, are outweighed when the texts are long.
        m = 500
        cases = [
            ('inline', lambda n: ('![' + 'x' * m) * n + '](c)' * n),
            ('reference', lambda n: ('![' + 'x' * m) * n + '][r]' * n + '\n\n[r]: /u\n'),
        ]
        for name, source in cases:
            with self.subTest(name):
                small, large = (work_of(source(n)) for n in (100, 200))
                self.assertLess(large, 2.5 * small)

    def test_emphasis_pairs_as_commonmark_says(self):
        # Each output is what CommonMark gives, and each changes if process_emphasis reads on
        # from the wrong delimiter after a match, keeps a delimiter it should drop, or looks for
        # an opener too far down or outside the link it is processing.
        cases = [
            ('(b)_*__*_', '<p>(b)<em><em>__</em></em></p>\n'),
            ('**a__*[**"', '<p><strong>a__*[</strong>"</p>\n'),
            ('**_*__*', '<p>**_<em>__</em></p>\n'),
            ('a*_[_](b)*', '<p>a*_<a href="b">_</a>*</p>\n'),
            ('*" **"*', '<p>*" *<em>"</em></p>\n'),
            ('[**(b)  ![****__]* [', '<p>[**(b)  ![***<em>__]</em> [</p>\n'),
        ]
        for source, html in cases:
            with self.subTest(source=source):
                self.assertEqual(markdown(source + '\n'), html)

    def test_match_obj_reads_a_text_left_out_from_its_string(self):
        match = MatchObj(0, 5, (1, 4, core_tokens.UNREAD), (-1, -1, None), string='*abc*')
        self.assertEqual(match.fields, ((1, 4, 'abc'), (-1, -1, None)))
        self.assertEqual((match.start(1), match.end(1), match.group(1), match.group(2)), (1, 4, 'abc', None))

    def test_match_obj(self):
        match = MatchObj(0, 2, (0, 1, 'a'), (1, 2, 'b'))
        self.assertEqual(match.start(), 0)
        self.assertEqual(match.start(1), 0)
        self.assertEqual(match.start(2), 1)
        self.assertEqual(match.end(), 2)
        self.assertEqual(match.end(1), 1)
        self.assertEqual(match.end(2), 2)
        self.assertEqual(match.group(), 'ab')
        self.assertEqual(match.group(1), 'a')
        self.assertEqual(match.group(2), 'b')

    def test_delimiter(self):
        delimiter = Delimiter(4, 6, 'abcd**')
        self.assertEqual(delimiter.type, '**')
        self.assertEqual(delimiter.number, 2)
        self.assertEqual(delimiter.active, True)
        self.assertEqual(delimiter.start, 4)
        self.assertEqual(delimiter.end, 6)

    def test_delimiter_remove_left(self):
        delimiter = Delimiter(4, 6, 'abcd**')
        self.assertTrue(delimiter.remove(1, left=True))
        self.assertEqual(delimiter.number, 1)
        self.assertEqual(delimiter.start, 5)
        self.assertEqual(delimiter.end, 6)
        self.assertEqual(delimiter.type, '*')

    def test_delimiter_remove_right(self):
        delimiter = Delimiter(4, 6, 'abcd**')
        self.assertTrue(delimiter.remove(1, left=False))
        self.assertEqual(delimiter.number, 1)
        self.assertEqual(delimiter.start, 4)
        self.assertEqual(delimiter.end, 5)
        self.assertEqual(delimiter.type, '*')

    def test_delimiter_remove_right_from_longer_run(self):
        delimiter = Delimiter(4, 8, 'abcd****')
        self.assertTrue(delimiter.remove(1, left=False))
        self.assertEqual(delimiter.number, 3)
        self.assertEqual(delimiter.start, 4)
        self.assertEqual(delimiter.end, 7)
        self.assertEqual(delimiter.type, '***')

    def test_delimiter_remove_empty(self):
        delimiter = Delimiter(4, 6, 'abcd**')
        self.assertFalse(delimiter.remove(2))

    def test_follows(self):
        string = '(foobar)'
        self.assertTrue(follows(string, 6, ')'))
        self.assertFalse(follows(string, 6, '('))
        self.assertFalse(follows(string, 7, ')'))

    def test_shift_whitespace(self):
        string = ' \n\t\rfoo'
        self.assertEqual(shift_whitespace(string, 0), 4)
        self.assertEqual(shift_whitespace('', 0), 0)

    def test_is_control_char(self):
        char = chr(0)
        self.assertTrue(is_control_char(char))
        self.assertFalse(is_control_char('a'))

    def test_find_link_image_without_brackets_skips_removed_openers(self):
        # Called without its stack of openers, find_link_image works them out
        # from the list, leaving out the one marked removed.
        string = '[a [b](c)'
        delimiters = [Delimiter(0, 1, string), Delimiter(3, 4, string)]
        delimiters[1].removed = True
        matches = []
        self.assertEqual(find_link_image(string, 5, delimiters, matches), 8)
        self.assertEqual([(m.type, m.start(), m.end()) for m in matches],
                         [('Link', 0, 9)])
        self.assertEqual(delimiters, [])

    def test_deactivate_delimiters(self):
        s = 'abc'
        delimiters = [Delimiter(0, 1, s), Delimiter(1, 2, s), Delimiter(2, 3, s)]
        deactivate_delimiters(delimiters, 2, 'b')
        self.assertTrue(delimiters[0].active)
        self.assertFalse(delimiters[1].active)
        self.assertTrue(delimiters[2].active)

    def test_preceded_by(self):
        whitespace = ' \t\n\r'
        self.assertTrue(preceded_by(1, ' abc', whitespace))
        self.assertTrue(preceded_by(0, 'aabc', whitespace))
        self.assertFalse(preceded_by(1, 'aabc', whitespace))
        self.assertFalse(preceded_by(0, 'aabc', 'abc'))

    def test_succeeded_by(self):
        whitespace = ' \t\n\r'
        self.assertTrue(succeeded_by(3, 'abc ', whitespace))
        self.assertTrue(succeeded_by(4, 'abcc', whitespace))
        self.assertFalse(succeeded_by(3, 'abcc', whitespace))
        self.assertFalse(succeeded_by(4, 'abcc', 'abc'))

    def test_code_spans_start_at_unescaped_backticks(self):
        for source, html in [
            ('a\\\\`c`', 'a\\<code>c</code>'),
            ('\\``b`', '`<code>b</code>'),
            ('\\```b``', '`<code>b</code>'),
        ]:
            with self.subTest(source=source):
                self.assertEqual(markdown(source + '\n'),
                                 '<p>{}</p>\n'.format(html))
