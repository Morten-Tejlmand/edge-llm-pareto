"""The live checker must detect the pilot's input/output tokenizer corruption."""
import asyncio
import json
import unittest

import httpx

from edge_llm_pareto.tokenizer_validation import validate_vllm


class Reference:
    def encode(self, text):
        return [0] + [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids if i)

    def identity(self):
        return dict(repo='reference', revision='pinned')


class TemplateBosReference(Reference):
    """Gemma 4: BOS (id 0) is added by the chat template, not by /tokenize."""
    template_bos, bos_id = True, 0


def server(corruption=None):
    reference = Reference()

    def handle(request):
        body = json.loads(request.content)
        if request.url.path == '/tokenize':
            text = body['prompt'].replace(' ', '') if corruption == 'encode' else body['prompt']
            ids = reference.encode(text)
            if corruption in ('template_bos', 'reasoning'):
                ids = ids[1:]
            return httpx.Response(200, json=dict(tokens=ids))
        if request.url.path == '/detokenize':
            text = reference.decode(body['tokens'])
            if corruption == 'decode':
                text = text.replace(' ', 'Ġ').replace('\n', 'Ċ')
            return httpx.Response(200, json=dict(prompt=text))
        if request.url.path in ('/v1/completions', '/v1/chat/completions'):
            text = 'Between September\nKøbenhavn.'
            ids = reference.encode(text)[1:] + [0]  # Include a special EOS token.
            reasoning = None
            if corruption in ('reasoning', 'reasoning_output') and request.url.path == '/v1/chat/completions':
                reasoning = 'Think.'  # Parsed out of the content by the server.
                ids = reference.encode(reasoning)[1:] + ids
                if corruption == 'reasoning_output':
                    text = 'Something else.'
            if corruption == 'output':
                text = text.replace(' ', 'Ġ').replace('\n', 'Ċ')
            tokens = [f'token_id:{i}' for i in ids]
            if corruption == 'missing':
                tokens = []
            usage = dict(completion_tokens=len(ids) + (1 if corruption == 'usage' else 0))
            def chunk(text, tokens, first=True):
                if request.url.path == '/v1/chat/completions':
                    field = 'delta' if body['stream'] else 'message'
                    message = dict(content=text)
                    if reasoning is not None:
                        message['reasoning'] = reasoning if first else ''
                    return dict(choices=[{field: message,
                        'logprobs': dict(content=[dict(token=t) for t in tokens])}])
                return dict(choices=[dict(text=text, logprobs=dict(tokens=tokens))])
            if body['stream']:
                chunks = [chunk(text[:8], tokens[:8]), chunk(text[8:], tokens[8:], first=False), dict(choices=[], usage=usage)]
                frames = ''.join('data: ' + json.dumps(c) + '\n\n' for c in chunks) + 'data: [DONE]\n\n'
                return httpx.Response(200, text=frames, headers={'content-type': 'text/event-stream'})
            return httpx.Response(200, json=dict(chunk(text, tokens), usage=usage))
        return httpx.Response(404)
    return httpx.MockTransport(handle)


class TokenizerValidationTests(unittest.TestCase):
    def check(self, corruption=None, reference=None):
        tasks = [dict(id='one', prompt='Who sells lesson plans?', answers=['A teacher', 'Teachers'])]
        return asyncio.run(validate_vllm(base_url='http://test/v1', model='test',
            reference=reference or Reference(), tasks=tasks, transport=server(corruption)))

    def test_template_bos_and_parsed_reasoning_pass(self):
        # Gemma 4 on vLLM: /tokenize omits the template's BOS, and the reasoning
        # parser moves the thought channel out of the content.
        record = self.check('reasoning', TemplateBosReference())
        self.assertTrue(record['valid'], record['mismatches'])
        self.assertEqual(record['generations'][2]['reasoning'], 'Think.')
        # Only template-derived BOS may be missing from /tokenize.
        self.assertFalse(self.check('template_bos')['valid'])
        # Parsed reasoning does not excuse an answer the IDs do not contain.
        record = self.check('reasoning_output', TemplateBosReference())
        self.assertIn('generated_decode', [m['kind'] for m in record['mismatches']])

    def test_correct_input_output_and_stream_usage_pass(self):
        record = self.check()
        self.assertTrue(record['valid'])
        self.assertEqual(record['input_cases'], 5)
        self.assertEqual(len(record['generations']), 4)

    def test_corruption_and_missing_usage_are_rejected(self):
        for corruption, expected in [('encode', 'encode'), ('decode', 'decode'),
                                     ('output', 'generated_decode'), ('usage', 'output_usage'),
                                     ('missing', 'missing_output_token_ids')]:
            with self.subTest(corruption=corruption):
                record = self.check(corruption)
                self.assertFalse(record['valid'])
                self.assertIn(expected, [m['kind'] for m in record['mismatches']])
