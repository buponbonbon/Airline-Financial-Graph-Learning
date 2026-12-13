"""Common prepared inputs for the tail-risk tractability and archival tests."""

from pathlib import Path


def arguments(p):
    p.add_argument('--municipal-cache',type=Path,default=Path('cache/municipal/vendor'))
    p.add_argument('--kuopio-cache',type=Path,default=Path('cache/kuopio/vendor'))
    p.add_argument('--tyreso-cache',type=Path,default=Path('cache/tyreso/vendor'))


def panel(a):
    return {
        'akaa':(a.municipal_cache,range(1,6)),
        'mynamaki':(a.municipal_cache,range(1,6)),
        'kuopio':(a.kuopio_cache,range(1,7)),
        'tyreso':(a.tyreso_cache,(9,)),
    }
