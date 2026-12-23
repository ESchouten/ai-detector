import type { Fact } from '../facts.ts';

/** How the application speaks of the individuals of a kind, in the language of the interface. */
export interface Words {
	/** All of them, as their page is called. */
	title: string;
	/** What naming them is for. */
	about: string;
	/** What to do to recognise them. */
	turnOn: string;
	/** Above the live picture in which they can be named. */
	tap: string;
	/** Those that have a name. */
	named: string;
	/** That there are none yet. */
	noneNamed: string;
	/** Asks who one is. */
	who: string;
	/** Asks whether one is this one. */
	isIt(name: string): string;
	/** One in full, where it is not clear yet what it is. */
	called(name: string): string;
}

/** Something the setup offers to do on a camera, as a preset sets it. */
export interface Task {
	name: string;
	/** What it looks for, in one line. */
	about: string;
	/** The ID of a detector preset, or of an identity preset when it is to recognise them. */
	preset: string;
	identity?: boolean;
}

/** What the application knows of a kind of individual. */
export interface Kind {
	/** What the setup offers. */
	tasks(): Task[];
	words(): Words;
	/** What can be known of one. */
	facts(): Fact[];
	/** The detector presets that are about them, by ID. */
	presets: string[];
}
