from cards import A, TOP_LEFT, card
from client import COUNT, MESSAGES, rejected, user


def test_visual_tokens_at_context_limit(server):
    limit = server.get("models")["data"][0]["context_length"]
    assert 512 <= limit <= 8192, "Use a dedicated server with a 512–8192 token context."
    small = card(A, (256, 256))
    large = card(A, (640, 512))

    def prompt(n, *images):
        return user("Padding:" + " x" * n + "\n", *images, TOP_LEFT)

    def count(turns):
        return server.reply(COUNT, turns)[1]

    base = count(prompt(0, small))
    n = limit - base - 1
    n += limit - 1 - count(prompt(n, small))
    fits = prompt(n, small)
    assert count(fits) == limit - 1
    assert server.reply(MESSAGES, fits, budget=1)[1] == limit - 1
    too_large = server.body(MESSAGES, prompt(n, small, large), budget=1)
    rejected(server.post(MESSAGES, too_large), "context|length|limit|tokens")
