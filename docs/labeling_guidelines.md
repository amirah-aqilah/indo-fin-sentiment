# Labeling guidelines

The same rules apply to the LLM labels and the hand-labeled gold set, so the two are comparable.

**Question to ask:** *Reading only this headline, would a typical investor in the Indonesian market see this as good news, bad news, or neither?*

The perspective is the market or investor. It is not whether the event is morally good, and it is not the reader's personal view.

| Label | Use when | Examples |
|---|---|---|
| `positive` | Prices, earnings, flows or the economy are moving in a favorable direction, or the news is likely to lift sentiment | *IHSG Menguat 1%, Asing Borong Saham Bank* · *Laba BBRI Naik 12%* · *Rupiah Perkasa ke Rp15.500/US$* |
| `negative` | Prices falling, losses, outflows, defaults, scandals, crises, regulatory sanctions, or the news is likely to hurt sentiment | *IHSG Ambruk 2%* · *Asing Kabur Rp1 T* · *Emiten Ini Terancam Delisting* |
| `neutral` | Informational or procedural news with no clear direction: schedules, explainers, listings of facts, mixed signals, questions | *Jadwal Pembagian Dividen Pekan Ini* · *BEI Buka Lowongan untuk Fresh Graduate* · *Ini Daftar Saham LQ45 Terbaru* |

## Tie-breakers

1. **Mixed headlines:** label the part that's the main point (usually the main clause). *Meski IHSG Merah, Asing Borong 10 Saham* is about foreign buying, so `positive`.
2. **Rupiah:** *menguat/perkasa* = `positive`, *melemah/loyo* = `negative`.
3. **Commodity prices:** treat a commodity rally as `positive` unless the headline frames it as a cost or a problem (e.g. inflation worries).
4. **Rate hikes, tax changes and policy:** `neutral` unless the headline signals a market reaction or clearly frames it as good or bad.
5. **Clickbait questions** (*Saham Ini Bakal Terbang?*): label the direction implied; if no direction, `neutral`.
6. **Not sure after 5 seconds?** Use `neutral`.
