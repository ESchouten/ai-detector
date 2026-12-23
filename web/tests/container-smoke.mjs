// Run inside the final image, without repository dependencies or host data mounts.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { once } from 'node:events';

// The detector the web application starts and supervises in this image, and the FFmpeg with it.
const detector = process.env.AIDETECTOR_EXECUTABLE;
execFileSync(detector, ['--version'], { stdio: 'inherit', timeout: 60000 });
const ffmpeg = JSON.parse(execFileSync(detector, ['--ffmpeg'], { timeout: 60000 }));
execFileSync(ffmpeg, ['-version'], { stdio: 'inherit', timeout: 10000 });
// Everything that watching needs can be loaded.
execFileSync('python3', ['-c', 'import cv2, torch, ultralytics, aidetector.bootstrap'], {
	stdio: 'inherit',
	timeout: 60000
});

const deadline = setTimeout(() => {
	console.error('Container startup or shutdown exceeded 30 seconds');
	process.exit(1);
}, 30000);

process.env.PORT = '0';
await import('/app/node-server.mjs');
const { server } = await import('/app/build/index.js');
try {
	if (!server.listening) await once(server, 'listening');
	const response = await fetch(`http://127.0.0.1:${server.address().port}/setup`);
	assert.equal(response.status, 200, await response.text());
	assert.match(response.headers.get('content-type'), /text\/html/);
	console.info('Container passed: setup page, FFmpeg and detector');
} finally {
	server.closeAllConnections();
	await new Promise((resolve, reject) =>
		server.close((error) => (error ? reject(error) : resolve()))
	);
	clearTimeout(deadline);
}
