"""Addendum Y2: does a 10-minute sample of FRESCO/Stampede describe the ten minutes before its time stamp or those after it? One month, jobs on whole hosts.
First sample of a job on a host: if it looks back, its CPU value grows with the time since the start; last sample: if it looks ahead, its value falls with the time left to the end. usage: ab1_fresco_direction.py MONTH OUT.csv"""
import sys; MONTH, DEST = sys.argv[1:3]; src = open('/mnt/project-files/paper2/code/j0_fresco.py').read(); src = src[:src.index("@njit\ndef thin")]; sys.argv = ['x', 'S', '0', '1']; exec(compile(src, 'j0', 'exec'))
raw = subprocess.run(['curl', '-sSL', '--retry', '4', '-m', '900', URL + MONTH + '.zip'], capture_output=True, check=True).stdout; z = zipfile.ZipFile(io.BytesIO(raw)); print(MONTH, round(len(raw) / 1e6), 'MB'); T = []
for x in z.infolist():
    if x.filename.endswith('.parquet') and '_S.' in x.filename:
        y = read(z, x.filename)
        if y is not None: T.append(y.select(['t', 'a', 'e', 'host', 'jid', 'cpu', 'st']))
d = pa.concat_tables(T).to_pandas().sort_values(['host', 'jid', 't'], kind='stable').drop_duplicates(['host', 'jid', 't']); d = d[d.e - d.a >= 7200]; g = d.groupby(['host', 'jid'], sort=False); n = g.cpu.transform('size'); i = g.cumcount(); d['typ'] = g.cpu.transform('median'); d = d[(d.typ > 30) & (n >= 8)]; i = i[d.index]; n = n[d.index]
first, last = d[i == 0], d[(i == n - 1) & (d.st == 'COMPLETED')]; r = []
for nm, q, off in (('first sample, minutes since the start', first, first.t - first.a), ('last sample, minutes to the end', last, last.e - last.t)):
    q = q.assign(off=off / 60, ratio=q.cpu / q.typ); q = q[(q.off > -10) & (q.off < 40)]; q['bin'] = pd.cut(q.off, [-10, 0, 2, 4, 6, 8, 10, 12, 15, 20, 40]); a = q.groupby('bin', observed=True).ratio.agg(['size', 'median', 'mean']).reset_index(); a.insert(0, 'what', nm); r.append(a)
r = pd.concat(r); r.to_csv(DEST, index=False); print(r.round(3).to_string(index=False)); print('missing cpu in the first sample', first.cpu.isna().mean().round(3), 'in the last', last.cpu.isna().mean().round(3)); print('sample minute within the ten', (d.t // 60 % 10).value_counts(normalize=True).head(3).round(3).to_dict())
