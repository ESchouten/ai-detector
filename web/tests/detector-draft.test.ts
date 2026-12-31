import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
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

/** The page's session storage, for the length of a test. */
function sessionStorageIs(t: TestContext, get: () => Partial<Storage>) {
	const own = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
	Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, get });
	t.after(() => {
		if (own) Object.defineProperty(globalThis, 'sessionStorage', own);
		else Reflect.deleteProperty(globalThis, 'sessionStorage');
	});
}

test('a draft survives leaving the page without its webhooks, which can hold passwords', (t) => {
	const values = new Map<string, string>();
	sessionStorageIs(t, () => ({
		getItem: (key: string) => values.get(key) ?? null,
		setItem: (key: string, value: string) => void values.set(key, value),
		removeItem: (key: string) => void values.delete(key)
	}));
	assert.equal(readDraft('draft'), null);
	writeDraft('draft', draft);
	assert.doesNotMatch(values.get('draft')!, /secret/);
	const everything = {
		cameras: ['barn', 'yard'],
		recipients: ['recipient-1', 'recipient-2'],
		connections: ['connection-1', 'connection-2'],
		alarm: true
	};
	assert.deepEqual(restoreDraft(readDraft('draft')!, opened, everything), draft);
	writeDraft('draft', null);
	assert.equal(values.size, 0);
	values.set('draft', '{broken');
	assert.equal(readDraft('draft'), null);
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

test('storage that is unavailable or full does not interrupt editing, saving or discarding', (t) => {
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
	for (const storage of [denied, full]) {
		sessionStorageIs(t, storage);
		assert.equal(readDraft('draft'), null);
		assert.doesNotThrow(() => writeDraft('draft', draft));
		assert.doesNotThrow(() => writeDraft('draft', null));
	}
});
