import assert from 'node:assert/strict';
import { test } from 'node:test';
import { error } from '@sveltejs/kit';
import { errorMessage } from '../src/lib/remote-calls.ts';

test('what the server says to a person is shown, and a fault of the server is not', () => {
	const shown = (status: number, message: string) => {
		try {
			error(status, message);
		} catch (cause) {
			return errorMessage(cause, 'Try again.');
		}
	};
	assert.equal(
		shown(400, 'Check the camera power and network.'),
		'Check the camera power and network.'
	);
	assert.equal(shown(500, 'Internal Error'), 'Try again.');
	assert.equal(
		errorMessage(new Error('Network interrupted.'), 'Try again.'),
		'Network interrupted.'
	);
	assert.equal(errorMessage(null, 'Try again.'), 'Try again.');
});
