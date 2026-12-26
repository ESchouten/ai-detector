import type { Kinds } from '#lib/kinds.ts';

declare global {
	namespace App {
		interface Locals {
			deviceId?: string;
		}
		interface PageData {
			/** What the application knows of the kinds, on every page that needs settings. */
			kinds?: Kinds;
		}
	}
}

export {};
