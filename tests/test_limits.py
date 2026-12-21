from core.limits import RateLimiter


def test_limiter_blocks_after_limit_and_recovers():
    lim = RateLimiter(limit=3, window=60)
    assert [lim.allow(now=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert lim.allow(now=61)                       # oldest event left the window
