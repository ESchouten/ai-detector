import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sendTelegramTest } from '../src/lib/server/telegram.ts';
import { TelegramInbox } from '../src/lib/server/telegram-inbox.ts';
import { telegramApi } from './support/telegram.ts';

test('a test alert is clearly labelled and Telegram rejection reaches the caller', async (t) => {
	const { calls, replies } = telegramApi(t);
	replies.sendMessage = () => Response.json({ ok: false, description: 'Chat not found' });
	await assert.rejects(sendTelegramTest('fixture-token', 'fixture-chat'), /Chat not found/);
	assert.match(String(calls[0].body.text), /setup test/);
	assert.match(String(calls[0].body.text), /confirm receipt/);
});

test('unavailable Telegram gives internet guidance without exposing request credentials', async (t) => {
	const { replies } = telegramApi(t);
	for (const failure of [
		new TypeError('fetch failed for https://api.telegram.org/botsecret-token/getUpdates'),
		new DOMException('The operation was aborted due to timeout', 'TimeoutError')
	]) {
		replies.getUpdates = () => Promise.reject(failure);
		await assert.rejects(new TelegramInbox().receive('secret-token'), (error: Error) => {
			assert.match(error.message, /internet connection/);
			assert.match(error.message, /Local monitoring can continue/);
			assert.doesNotMatch(error.message, /secret-token/);
			return true;
		});
	}
});

test('the Telegram request deadline aborts the fetch and gives connection guidance', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const { calls, replies } = telegramApi(t);
	replies.getUpdates = ({ signal }) =>
		new Promise((_resolve, reject) => {
			signal.addEventListener('abort', () => reject(signal.reason), { once: true });
		});
	const request = assert.rejects(
		new TelegramInbox().receive('fixture-token'),
		/internet connection/
	);
	assert.equal(calls.length, 1);
	t.mock.timers.tick(10000);
	await request;
	assert.equal(calls[0].signal.aborted, true);
});
