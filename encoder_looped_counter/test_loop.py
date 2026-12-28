"""Does the loop do its job? Chains of patches, where each beats only the next one, and random crowds."""
import torch

from evaluate import SET, load, one_pass_keep, rule, looped_keep, run

m, g = load(), torch.Generator().manual_seed(0)
# chain: n patches in a row; scores fall slowly (all inside the cutoff). Right answer when each kept patch drops only the next: ceil(n / 2)
for n in (2, 3, 4, 5, 8, 12):
    size, step = .12, .010                                      # octave 1/8, WIDTH 0.4: neighbours 0.010 apart are beaten by > 0.04
    s = torch.full((1, 40), -30.)
    s[0, :n] = -1 - .05 * torch.arange(n)
    b = torch.full((1, 40, 4), .9)
    b[0, :n] = torch.stack([.2 + step * torch.arange(n), torch.full((n,), .3), torch.full((n,), size), torch.full((n,), size)], 1)
    p, loops = run(m, s.cuda(), b.cuda())
    one, loop = (rule(k, s.cuda(), b.cuda(), **SET).item() for k in (one_pass_keep, looped_keep))
    print(f"chain of {n:2d}: network {p.item()}, looped rule {loop}, one-pass rule {one}, loops {loops[0]}")
s = (-1 - 1.2 * torch.rand(400, 100, generator=g)).sort(1, descending=True).values
b = torch.cat([.1 + .5 * torch.rand(400, 100, 2, generator=g), .03 + .3 * torch.rand(400, 100, 2, generator=g)], -1)
s = torch.cat([s, torch.full((400, 1), -30.)], 1).cuda()
b = torch.cat([b, torch.full((400, 1, 4), .5)], 1).cuda()
p, loops = run(m, s, b, 20)
r = rule(looped_keep, s, b, **SET)
print("random crowds: network = looped rule on", int((p == r).sum()), "of 400; differs from one pass on",
      int((r != rule(one_pass_keep, s, b, **SET)).sum()), "; loops up to", max(loops), "; mean count", r.float().mean().item())
