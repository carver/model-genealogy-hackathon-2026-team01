# ruff: noqa: E501, E401, E701, E702, E731, E741, F401, I001
src=open('sweep3.py').read().split('for v in (None, 100.0')[0]
exec(src)
for m in (2.0, 1.1, 0.5): run(f"ALL x{m} var 0.0", allexact(0.0, m))
for m in (0.6,0.7,0.75,0.8,0.85,0.9,0.93,0.95,0.97,0.98,0.99,1.0,1.01,1.03,1.06,1.15,1.2,1.3): run(f"ALL x{m} var 1.0", allexact(1.0, m))
