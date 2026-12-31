import { amount, calendarDate } from './format.ts';

/** Something that a connected system knows of an individual besides who it is. */
export interface Fact {
	name: string;
	/** A number can be one of days; a date is written as 2026-10-03. */
	type: 'text' | 'number' | 'days' | 'date';
	value: string | number;
}

/** A fact as people read it. */
export function readable(fact: Fact): string {
	switch (fact.type) {
		case 'number':
			return amount(Number(fact.value));
		case 'days':
			return amount(Number(fact.value), 'day');
		case 'date':
			return calendarDate(fact.value);
		case 'text':
			return String(fact.value);
	}
}
