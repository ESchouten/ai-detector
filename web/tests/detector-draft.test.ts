import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readDraft, restoreDraft, writeDraft } from '../src/lib/detector-draft.ts';
import { detectorOn } from './support/configuration.ts';

const webhook = { url: 'https://farm.example/hook?token=secret' };
const opened = detectorOn(['barn'], {
	exporters: { disk: [], telegram: [], webhook: [webhook], alarm: false }
});
const draft = {
	...detectorOn(['barn', 'yard'], {
		name: 'North pen',
		vlm: [
			{ prompt: 'Is it there?', connection: 'connection-1' },
			{ prompt: 'Still?', connection: 'connection-2' }
		]
	}),
	exporters: {
		disk: [{ directory: 'pen' }],
		telegram: [{ recipient: 'recipient-1' }, { recipient: 'recipient-2', alert_every: 2 }],
		webhook: [webhook],
		alarm: true
	}
};

test('a draft survives leaving the page without its webhooks, which can hold passwords', () => {
	const values = new Map<string, string>();
	const storage = () => ({
		getItem: (key: string) => values.get(key) ?? null,
		setItem: (key: string, value: string) => void values.set(key, value),
		removeItem: (key: string) => void values.delete(key)
	});
	assert.equal(readDraft('draft', storage), null);
	writeDraft('draft', draft, storage);
	assert.doesNotMatch(values.get('draft')!, /secret/);
	const everything = {
		cameras: ['barn', 'yard'],
		recipients: ['recipient-1', 'recipient-2'],
		connections: ['connection-1', 'connection-2'],
		alarm: true
	};
	assert.deepEqual(restoreDraft(readDraft('draft', storage)!, opened, everything), draft);
	writeDraft('draft', null, storage);
	assert.equal(values.size, 0);
	values.set('draft', '{broken');
	assert.equal(readDraft('draft', storage), null);
});

test('a draft comes back without the cameras, recipients and connections that are gone', () => {
	const restored = restoreDraft(draft, opened, {
		cameras: ['yard'],
		recipients: ['recipient-2'],
		connections: ['connection-2'],
		alarm: false
	});
	assert.deepEqual(restored, {
		...draft,
		cameras: { yard: {} },
		vlm: [{ prompt: 'Is it there?' }, { prompt: 'Still?', connection: 'connection-2' }],
		exporters: {
			disk: [{ directory: 'pen' }],
			telegram: [{ recipient: 'recipient-2', alert_every: 2 }],
			webhook: [webhook],
			alarm: false
		}
	});
});

test('storage that is unavailable or full does not interrupt editing, saving or discarding', () => {
	const denied = () => {
		throw new DOMException('Storage disabled', 'SecurityError');
	};
	const full = () => ({
		getItem: () => null,
		setItem: () => {
			throw new DOMException('Full', 'QuotaExceededError');
		},
		removeItem: denied
	});
	assert.equal(readDraft('draft', denied), null);
	for (const storage of [denied, full]) {
		assert.doesNotThrow(() => writeDraft('draft', draft, storage));
		assert.doesNotThrow(() => writeDraft('draft', null, storage));
	}
});
