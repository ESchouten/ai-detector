import assert from 'node:assert/strict';
import { test } from 'node:test';
import { wordsFor, wordsForAll } from '../src/lib/kinds.ts';
import { LOCALES } from '../src/lib/locales.ts';
import { kindFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { kindOfPreset, knownKinds, knownTasks, rememberKinds } from '../src/lib/server/kinds.ts';
import { messageWords } from '../src/lib/server/message-words.ts';
import { runInLanguage } from '../src/lib/server/request-language.ts';
import { settings } from './support/configuration.ts';
import { kinds } from './support/kinds.ts';

const [cow] = kinds;

test('a preset is about the kind that names it, in each of its modes', () => {
	assert.equal(kindOfPreset('cow-catcher'), 'cow');
	assert.equal(kindOfPreset('calving-catcher.low-power'), 'cow');
	assert.equal(kindOfPreset('cow-catcher-yard'), undefined);
	assert.equal(kindOfPreset('general'), undefined);
});

test('one of a kind the application knows is called what it is, any other by its name', () => {
	const known = knownKinds();
	assert.equal(wordsFor(known, 'cow').called('412'), 'Cow 412');
	assert.equal(wordsFor(known, 'goat').called('412'), '412');
	assert.equal(wordsForAll(known, [{ id: 'cow' }]).title, 'Cows');
	assert.equal(wordsForAll(known, [{ id: 'cow' }, { id: 'goat' }]).title, 'Identities');
});

test('a kind speaks the language of who asks, and English where it is not translated', (t) => {
	const inDutch = <T>(read: () => T) => runInLanguage({ language: 'nl' }, read);
	assert.equal(wordsFor(inDutch(knownKinds), 'cow').isIt('$& 412'), 'Is dit koe $& 412?');
	assert.equal(inDutch(knownTasks)[0].name, 'Tochtigheid');
	const fertility = inDutch(knownKinds).cow!.facts.find(({ id }) => id === 'reproduction')!;
	assert.equal(fertility.type === 'choice' && fertility.choices.pregnant, 'Drachtig');

	t.after(() => rememberKinds(kinds));
	rememberKinds([{ ...cow, translations: { nl: { Cows: 'Koeien' } } }]);
	const { title, named } = wordsFor(inDutch(knownKinds), 'cow');
	assert.deepEqual([title, named], ['Koeien', 'Named cows']);
});

test('the kinds that come with the application are translated into every language', () => {
	for (const kind of kinds) {
		const texts = [
			...Object.values(kind.words),
			...kind.tasks.flatMap(({ name, about }) => [name, about]),
			...kind.facts.flatMap((fact) => [
				fact.name,
				...(fact.type === 'choice' ? Object.values(fact.choices) : [])
			])
		];
		for (const language of LOCALES.slice(1)) {
			const translated = kind.translations[language] ?? {};
			assert.deepEqual(Object.keys(translated).sort(), [...new Set(texts)].sort(), language);
			for (const [text, translation] of Object.entries(translated))
				assert.equal(translation.includes('{name}'), text.includes('{name}'), translation);
		}
	}
});

test('a file of a kind says what is wrong with it', () => {
	const { id: _, name: __, ...file } = cow;
	assert.equal(kindFromFile('dairy-cow.json', file).name, 'Dairy Cow');
	assert.throws(
		() => kindFromFile('goat.json', { ...file, words: { ...file.words, called: 'Goat' } }),
		{ message: 'Invalid preset "goat.json": words.called is missing or invalid.' }
	);
});

test('messages of the detector call the kinds that are followed what they are', () => {
	const followed = { cow: {}, goat: {} } as unknown as ReturnType<typeof settings>['individuals'];
	assert.deepEqual(messageWords({ ...settings(), individuals: followed }).individuals, {
		cow: 'Cow {name}',
		goat: '{name}'
	});
});
