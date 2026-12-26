import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import {
	TelegramPairing,
	type TelegramPairingPoll,
	type TelegramPairingSession,
	type TelegramPairingState
} from '../src/lib/telegram-pairing.ts';

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
const session = (id: string): TelegramPairingSession => ({
	id,
	bot: { name: 'Farm', username: 'farm_bot' },
	url: 'https://t.me/farm_bot?start=fixture',
	expiresAt: Date.now() + 300000,
	qrDataUrl: 'data:image/png;base64,fixture'
});

/** A pairing on mocked timers with a server that answers as `api` says, and what came of it. */
function pair(t: TestContext, api: Partial<ConstructorParameters<typeof TelegramPairing>[0]> = {}) {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const states: TelegramPairingState[] = [];
	const cancelled: string[] = [];
	const pairing = new TelegramPairing(
		{
			begin: async () => session('pairing'),
			poll: async () => assert.fail('This pairing must not poll'),
			cancel: async ({ id }) => void cancelled.push(id),
			...api
		},
		(state) => states.push(state)
	);
	return { pairing, states, cancelled };
}

test('abandoning a pending begin cancels its eventual server session without updating the screen', async (t) => {
	const begin = Promise.withResolvers<TelegramPairingSession>();
	const { pairing, states, cancelled } = pair(t, { begin: () => begin.promise });
	const starting = pairing.start('fixture-token', 'private');
	await flush();
	await pairing.cancel();
	begin.resolve(session('late-session'));
	await starting;
	t.mock.timers.tick(10000);
	assert.deepEqual(cancelled, ['late-session']);
	assert.deepEqual(states.at(-1), { state: 'idle' });
	assert.ok(!states.some((state) => state.state === 'waiting'));
});

test('navigation or switching to manual setup retires an in-flight poll result', async (t) => {
	const poll = Promise.withResolvers<TelegramPairingPoll>();
	const { pairing, states, cancelled } = pair(t, { poll: () => poll.promise });
	await pairing.start('fixture-token', 'private');
	t.mock.timers.tick(2000);
	await pairing.cancel();
	poll.resolve({ state: 'matched', chat: { id: '123', name: 'Old recipient' } });
	await flush();
	assert.deepEqual(states.at(-1), { state: 'idle' });
	assert.ok(!states.some((state) => state.state === 'matched'));
	assert.deepEqual(cancelled, ['pairing']);
});

test('a matched phone stops polling and releases the session exactly once', async (t) => {
	let polls = 0;
	const { pairing, states, cancelled } = pair(t, {
		poll: async () => {
			polls++;
			return { state: 'matched', chat: { id: '123', name: 'Farmer' } };
		}
	});
	await pairing.start('fixture-token', 'private');
	t.mock.timers.tick(2000);
	await flush();
	t.mock.timers.tick(20000);
	assert.equal(polls, 1);
	assert.deepEqual(states.at(-1), { state: 'matched', chat: { id: '123', name: 'Farmer' } });
	await pairing.cancel();
	assert.deepEqual(cancelled, ['pairing']);
});

test('slow polling does not overlap and replacing a session waits for cancellation', async (t) => {
	const firstPoll = Promise.withResolvers<TelegramPairingPoll>();
	const cancellation = Promise.withResolvers<void>();
	let polls = 0;
	const beginnings: string[] = [];
	const { pairing } = pair(t, {
		begin: async ({ token }) => {
			beginnings.push(token);
			return session(token);
		},
		poll: () => {
			polls++;
			return firstPoll.promise;
		},
		cancel: () => cancellation.promise
	});
	await pairing.start('first', 'private');
	t.mock.timers.tick(2000);
	t.mock.timers.tick(10000);
	assert.equal(polls, 1);
	const replacing = pairing.start('second', 'private');
	await flush();
	assert.deepEqual(beginnings, ['first']);
	cancellation.resolve();
	await replacing;
	assert.deepEqual(beginnings, ['first', 'second']);
	firstPoll.resolve({ state: 'waiting' });
	await flush();
	await pairing.cancel();
	t.mock.timers.tick(10000);
	assert.equal(polls, 1);
});

test('expired pairing links stop locally and offer a fresh connection', async (t) => {
	const { pairing, states, cancelled } = pair(t, {
		begin: async () => ({ ...session('expired'), expiresAt: Date.now() - 1 })
	});
	await pairing.start('fixture-token', 'private');
	t.mock.timers.tick(2000);
	await flush();
	const last = states.at(-1);
	assert.ok(last?.state === 'failed');
	assert.match(last.message, /expired.*Connect Telegram/);
	assert.deepEqual(cancelled, ['expired']);
});
