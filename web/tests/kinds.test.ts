import assert from 'node:assert/strict';
import { test } from 'node:test';
import { wordsFor, wordsForAll } from '../src/lib/kinds.ts';
import { LOCALES, type Locale } from '../src/lib/locales.ts';
import { kindFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { aboutPreset, knownKinds, knownTasks, rememberKinds } from '../src/lib/server/kinds.ts';
import { messageWords } from '../src/lib/server/message-words.ts';
import { runInLanguage } from '../src/lib/server/request-language.ts';
import { settings } from './support/configuration.ts';
import { kinds } from './support/kinds.ts';

const [cow] = kinds;

test('a preset is about the kind that names it, in each of its modes', () => {
	const heat = { kind: 'cow', facts: ['fertility', 'inseminated', 'production'] };
	const calving = {
		kind: 'cow',
		facts: ['production', 'fertility', 'inseminated', 'expected_calving', 'lactation']
	};
	assert.deepEqual(aboutPreset('cow-catcher'), heat);
	assert.deepEqual(aboutPreset('calving-catcher.low-power'), calving);
	assert.equal(aboutPreset('cow-catcher-yard'), undefined);
	assert.equal(aboutPreset('general'), undefined);
});

test('sentences take in the word of a kind, and do without one that is not known', () => {
	const known = knownKinds();
	const { title, turnOn, named, called, isIt, ofClass } = wordsFor(known, 'cow');
	assert.deepEqual([title, turnOn, named], ['Cows', 'Recognise cows', 'Cows with a name']);
	assert.deepEqual([called('412'), isIt('$& bella')], ['Cow 412', 'Is this cow $& bella?']);

	const other = wordsFor(known, 'goat');
	assert.deepEqual([other.title, other.called('bella')], ['Identities', 'bella']);
	assert.deepEqual([ofClass('tail_up'), other.ofClass('tail_up')], ['Raised tail', 'Tail Up']);
	assert.equal(wordsForAll(known, [{ id: 'cow' }]).title, 'Cows');
	assert.equal(wordsForAll(known, [{ id: 'cow' }, { id: 'goat' }]).title, 'Identities');
});

test('a kind has its words in the language of who asks, and in English without them', (t) => {
	const heat = (language: Locale) =>
		runInLanguage({ language }, () => [knownKinds().cow!.many, knownTasks()[0].name]);
	assert.deepEqual(heat('nl'), ['koeien', 'Tochtigheid']);

	t.after(() => rememberKinds(kinds));
	const { en, nl } = cow.words;
	rememberKinds([{ ...cow, words: { en, nl: { ...nl, tasks: {} } } }]);
	assert.deepEqual(heat('nl'), ['koeien', 'Heat']);
	assert.deepEqual(heat('de'), ['cows', 'Heat']);
});

test('the kinds that come with the application have words in every language', () => {
	for (const { words } of kinds) {
		assert.deepEqual(Object.keys(words).sort(), [...LOCALES].sort());
		for (const { tasks, classes = {} } of Object.values(words)) {
			assert.deepEqual(Object.keys(tasks), Object.keys(words.en.tasks));
			assert.deepEqual(Object.keys(classes), Object.keys(words.en.classes ?? {}));
		}
	}
});

test('a file of a kind says what is wrong with it', () => {
	const { presets, words } = cow;
	assert.equal(kindFromFile('dairy-cow.json', { presets, words }).name, 'Dairy Cow');
	assert.throws(() => kindFromFile('goat.json', { presets, words: { en: { one: 'goat' } } }), {
		message: 'Invalid preset "goat.json": words.en.many, words.en.tasks is missing or invalid.'
	});
});

test('messages of the detector call the kinds that are followed what they are', () => {
	const followed = { cow: {}, goat: {} } as unknown as ReturnType<typeof settings>['individuals'];
	assert.deepEqual(messageWords({ ...settings(), individuals: followed }).individuals, {
		cow: 'Cow {name}',
		goat: '{name}'
	});
});
