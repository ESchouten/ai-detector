import assert from 'node:assert/strict';
import { test } from 'node:test';
import { normalizeConfig } from '../src/lib/configuration.ts';
import { kindOfPreset, wordsFor, wordsForAll } from '../src/lib/kinds/index.ts';
import { messageWords } from '../src/lib/server/message-words.ts';

test('a preset is about the kind that names it, in each of its modes', () => {
	assert.equal(kindOfPreset('cow-catcher'), 'cow');
	assert.equal(kindOfPreset('calving-catcher.low-power'), 'cow');
	assert.equal(kindOfPreset('cow-catcher-yard'), undefined);
	assert.equal(kindOfPreset('general'), undefined);
});

test('one of a kind the application knows is called what it is, any other by its name', () => {
	assert.equal(wordsFor('cow').called('412'), 'Cow 412');
	assert.equal(wordsFor('goat').called('412'), '412');
	assert.equal(wordsForAll([{ id: 'cow' }]).title, 'Cows');
	assert.equal(wordsForAll([{ id: 'cow' }, { id: 'goat' }]).title, 'Identities');
});

test('messages of the detector call the kinds that are followed what they are', () => {
	const config = normalizeConfig({ cameras: {}, detectors: {} });
	const kinds = { cow: {}, goat: {} } as unknown as typeof config.individuals;
	assert.deepEqual(messageWords({ ...config, individuals: kinds }).individuals, {
		cow: 'Cow {name}',
		goat: '{name}'
	});
});
