import test from 'node:test';
import assert from 'node:assert/strict';
import { parseHash, routeHash, compareNames, docsUrl, fuzzyMatch } from '../src/lib/routes.ts';

test('canonical workspaces and legacy 6 hashes preserve deep links cleanly', () => {
  for (const [tab, key, value] of [
    ['atlas', 'preset', 'a b'],
    ['ablations', 'lab', 'lab_1'],
    ['ablations', 'suite', 's1'],
    ['results', 'compare', 'a,b'],
    ['benchmarks', 'sub', 'leaderboard'],
    ['architectures', 'sub', 'composer'],
  ]) {
    const parsed = parseHash(routeHash(tab, { [key]: value }));
    assert.equal(parsed.tab, tab);
    assert.equal(parsed.params.get(key), value);
  }

  assert.equal(parseHash('#results').workspace, 'benchmarks');
  assert.equal(parseHash('#results').subView, 'results');
  assert.equal(parseHash('#leaderboard').workspace, 'benchmarks');
  assert.equal(parseHash('#leaderboard').subView, 'leaderboard');
  assert.equal(parseHash('#ablations').workspace, 'ablations');
  assert.equal(parseHash('#scaling').workspace, 'scaling');
  assert.equal(parseHash('#arena').workspace, 'architectures');
  assert.equal(parseHash('#arena').subView, 'arena');
  assert.equal(parseHash('#atlas').workspace, 'architectures');
  assert.equal(parseHash('#atlas').subView, 'atlas');
  assert.equal(parseHash('#contribute').params.get('section'), 'contribute');

  assert.equal(parseHash('#missing').workspace, 'benchmarks');
  assert.equal(parseHash('').workspace, 'benchmarks');
});

test('comparison links deduplicate and cap the selection', () => {
  assert.deepEqual(compareNames('a,b,a,c,d'), ['a', 'b', 'c']);
  assert.deepEqual(compareNames(null), []);
});

test('locale documentation routes and fuzzy search', () => {
  assert.equal(docsUrl('zh', 'protocol/'), './docs/zh-cn/protocol/');
  assert.equal(docsUrl('en', 'protocol/'), './docs/protocol/');
  assert.equal(docsUrl('zh', './docs/zh-cn/guide/'), './docs/zh-cn/guide/');
  assert.ok(fuzzyMatch('dga', 'dense_gqa'));
  assert.ok(!fuzzyMatch('xyz', 'dense_gqa'));
});
