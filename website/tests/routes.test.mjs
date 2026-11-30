import test from 'node:test';
import assert from 'node:assert/strict';
import { parseHash, routeHash, compareNames, docsUrl, fuzzyMatch } from '../src/lib/routes.ts';
test('deep links preserve encoded identifiers and default unknown tabs', () => {
  for (const [tab, key, value] of [['atlas','preset','a b'], ['ablations','lab','lab_1'], ['ablations','suite','s1'], ['results','compare','a,b']]) {
    const parsed = parseHash(routeHash(tab, {[key]:value}));
    assert.equal(parsed.tab, tab); assert.equal(parsed.params.get(key), value);
  }
  assert.equal(parseHash('#missing').tab, 'results');
  assert.equal(parseHash('').tab, 'results');
  assert.equal(parseHash('#contribute').params.get('section'), 'contribute');
});
test('comparison links deduplicate and cap the selection', () => {
  assert.deepEqual(compareNames('a,b,a,c,d'), ['a','b','c']);
  assert.deepEqual(compareNames(null), []);
});
test('locale documentation routes and fuzzy search', () => {
  assert.equal(docsUrl('zh','protocol/'), './docs/zh-cn/protocol/');
  assert.equal(docsUrl('en','protocol/'), './docs/protocol/');
  assert.equal(docsUrl('zh','./docs/zh-cn/guide/'), './docs/zh-cn/guide/');
  assert.ok(fuzzyMatch('dga','dense_gqa')); assert.ok(!fuzzyMatch('xyz','dense_gqa'));
});
