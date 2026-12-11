#!/usr/bin/env python3
import random
import string
print('\n'.join([''.join(random.choices(list(set(string.printable)-set(string.whitespace)),k=80-18)) for _ in range(43)]))
