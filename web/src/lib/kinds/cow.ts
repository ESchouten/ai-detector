import type { Fact } from '../facts.ts';
import type { Task, Words } from './kind.ts';

export const presets = ['cow-catcher', 'calving-catcher', 'calving-catcher-tailup'];

export function words(): Words {
	return {
		title: 'Cows',
		about:
			'Give a cow a name or number in the live picture or on a recording. Alerts and recordings then say which cow it is.',
		turnOn: 'Recognise cows',
		tap: 'Tap a cow in the picture to say which one it is. It can be named a few seconds after it appears.',
		named: 'Named cows',
		noneNamed: 'No cow has a name yet.',
		who: 'Which cow is this?',
		isIt: (name) => `Is this cow ${name}?`,
		called: (name) => `Cow ${name}`
	};
}

export function tasks(): Task[] {
	return [
		{ name: 'Heat', about: 'Cow Catcher sees one cow mount another.', preset: 'cow-catcher' },
		{
			name: 'Calving',
			about: 'Calving Catcher sees a calving start, from the water bag to the calf.',
			preset: 'calving-catcher'
		},
		{
			name: 'Recognise cows',
			about: 'Each cow is followed, and recognised by her coat once you gave her a name or number.',
			preset: 'cow',
			identity: true
		}
	];
}

/** What can be known of a cow. */
export function facts(): Fact[] {
	return [
		{ id: 'name', name: 'Name', type: 'text' },
		{ id: 'group', name: 'Group', type: 'text' },
		{ id: 'lactation', name: 'Lactation number', type: 'number' },
		{ id: 'calvingDate', name: 'Last calving', type: 'date' },
		{ id: 'daysInMilk', name: 'Since calving', type: 'number', unit: 'day' },
		{
			id: 'reproduction',
			name: 'Fertility',
			type: 'choice',
			choices: {
				open: 'Not pregnant',
				inseminated: 'Inseminated',
				pregnant: 'Pregnant',
				doNotBreed: 'Do not inseminate'
			}
		},
		{ id: 'daysSinceHeat', name: 'Since last heat', type: 'number', unit: 'day' },
		{ id: 'daysSinceInsemination', name: 'Since last insemination', type: 'number', unit: 'day' },
		{ id: 'inseminationsThisLactation', name: 'Inseminations this lactation', type: 'number' },
		{ id: 'expectedCalving', name: 'Expected to calve', type: 'date' },
		{ id: 'dryOffDate', name: 'Dry off', type: 'date' },
		{ id: 'birthDate', name: 'Born', type: 'date' },
		{ id: 'lifeNumber', name: 'Life number', type: 'text' }
	];
}
