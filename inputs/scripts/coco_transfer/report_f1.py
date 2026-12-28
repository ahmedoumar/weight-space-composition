"""Macro-F1 over the nine true counts, with paired image bootstrap contrasts."""
import csv
import json
import numpy as np

from prepare import OUT, save_csv


def main(out=OUT):
    rows = list(map(json.loads, (out / 'pairs.jsonl').read_text().splitlines()))
    labels = np.arange(1, 10)
    y = np.array([r['t'] for r in rows])
    assert np.array_equal(np.unique(y), labels)
    images, idx = np.unique([r['image'] for r in rows], return_inverse=True)
    n = len(images)
    assert np.all(np.bincount(idx) == 2)
    rng = np.random.default_rng(42)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=2000)])
    truth = y[:, None] == labels

    def score(pred):
        # Missing and out-of-range predictions never match a count, but the
        # true class still receives a false negative.
        guess = pred[:, None] == labels
        stats = np.zeros((n, 18))
        np.add.at(stats, idx, np.column_stack((2 * (truth & guess), truth.astype(int) + guess)))
        num, den = np.hsplit(weights @ stats, 2)
        f1 = np.divide(num, den, out=np.zeros_like(num), where=den>0)
        return f1[0], f1.mean(axis=1)

    report = []
    conditions = ['raw', *json.loads((out/'contract.json').read_text())['training_doses']]
    for model in ['qwen2b','qwen4b','qwen8b','internvl1b','internvl4b','internvl8b']:
        zero = None
        for cond in conditions:
            file = out / model / (cond + '.csv')
            if not file.is_file():
                continue
            with file.open() as f:
                rec = list(csv.DictReader(f))
            assert len(rec) == len(rows) and all(p['id']==r['id'] and int(p['true_answer'])==r['t']
                                                 for p,r in zip(rec,rows))
            pred = np.array([int(p['predicted_answer'] or '-1') for p in rec])
            by_count, macro = score(pred)
            low, high = np.percentile(macro[1:], [2.5,97.5])
            entry = dict(model=model, condition=cond, n=len(y), macro_f1=macro[0], lo=low, hi=high,
                         delta_vs_p000='', delta_lo='', delta_hi='')
            if cond == 'p000':
                zero = macro
            elif zero is not None:
                delta = macro-zero
                entry.update(delta_vs_p000=delta[0], delta_lo=np.percentile(delta[1:],2.5),
                             delta_hi=np.percentile(delta[1:],97.5))
            entry.update({f'f1_count_{i}': v for i,v in zip(labels,by_count)})
            report.append(entry)
            print(model, cond, f'{macro[0]*100:.2f}', np.round(100*np.array([delta[0],entry['delta_lo'],entry['delta_hi']]),2) if cond=='d1_p005' and zero is not None else '')
    save_csv(out/'macro_f1.csv',report)
    print('always 1', score(np.ones_like(y))[1][0])


if __name__ == '__main__':
    main()
