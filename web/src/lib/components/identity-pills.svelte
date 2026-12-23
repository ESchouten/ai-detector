<script lang="ts">
	import { Check } from '@lucide/svelte';
	import type { LiveBox, LiveFrame } from '#lib/generated/contract.ts';
	import {
		detectionBoxLabel,
		identityNames,
		isIndividual,
		nameOnLeft,
		pictureFit
	} from '#lib/live-boxes.ts';
	// The individuals the detector follows, as it draws them on the pictures it sends: a dot on
	// each, and a line from it to its name once it has one or resembles someone.
	let {
		frame,
		width,
		height,
		onselect,
		naming,
		selected
	}: {
		frame: LiveFrame;
		/** The overlay's size; the picture is fitted inside it. */
		width: number;
		height: number;
		/** Makes the names buttons, for saying who they are. */
		onselect?: (box: LiveBox) => void;
		/** While naming, the individuals themselves are buttons too, named or not. */
		naming: boolean;
		/** The sighting being named; its outline shows and its name stands out. */
		selected?: string;
	} = $props();
	const fit = $derived(pictureFit(frame.image, width, height));
	const small = $derived(frame.image.width * fit.scale < 480);
	const pill = $derived(small ? 20 : 28);
	// Nearer individuals are lower in the picture; their names go on top.
	const individuals = $derived(
		frame.boxes.filter(isIndividual).sort((a, b) => a.y1 + a.y2 - (b.y1 + b.y2))
	);
	// How wide each name is drawn, to tell on which side of its individual it has room.
	let widths = $state<number[]>([]);
	function outline(box: LiveBox): string {
		const points =
			box.outline.length > 2
				? box.outline
				: [
						[box.x1, box.y1],
						[box.x2, box.y1],
						[box.x2, box.y2],
						[box.x1, box.y2]
					];
		return points.map(([x, y]) => `${x},${y}`).join(' ');
	}
</script>

{#snippet name(box: LiveBox, names: string[], index: number)}
	<!-- Recognised or given a name, or only guessed from a likeness. -->
	{const sure = $derived(box.identity?.name != null)}
	<span
		bind:clientWidth={widths[index]}
		class={[
			'flex flex-none overflow-hidden rounded-full leading-none font-semibold drop-shadow-md',
			small ? 'h-5 text-[0.6875rem]' : 'h-7 text-sm',
			box.identity?.sighting === selected && 'ring-2 ring-white'
		]}
	>
		<span
			class={[
				'flex items-center bg-white whitespace-nowrap text-neutral-800',
				small ? 'px-1.5' : 'px-2.5'
			]}
		>
			{names.join(' / ')}
		</span>
		<span
			class={[
				'flex items-center justify-center',
				small ? 'w-5' : 'w-7',
				sure ? 'bg-blue-600 text-white' : 'bg-amber-400 text-neutral-900'
			]}
		>
			{#if sure}
				<Check class={small ? 'size-3' : 'size-4'} strokeWidth={3} />
			{:else}
				<span class="font-bold">?</span>
			{/if}
		</span>
	</span>
{/snippet}

{#if naming && onselect}
	<svg
		viewBox={`0 0 ${frame.image.width} ${frame.image.height}`}
		preserveAspectRatio="xMidYMid meet"
		class="absolute inset-0 size-full"
	>
		{#each individuals as box, index (index)}
			{#if box.identity}
				{const chosen = $derived(box.identity.sighting === selected)}
				<polygon
					points={outline(box)}
					stroke={chosen ? 'white' : 'none'}
					stroke-width="3"
					stroke-linejoin="round"
					vector-effect="non-scaling-stroke"
					role="button"
					tabindex="0"
					aria-label={`Name ${detectionBoxLabel(box)}`}
					class={[
						'pointer-events-auto cursor-pointer fill-transparent outline-none hover:fill-white/15 focus-visible:fill-white/25',
						chosen && 'fill-white/25'
					]}
					onclick={() => onselect(box)}
					onkeydown={(event) => {
						if (event.key !== /* @wc-ignore */ 'Enter' && event.key !== ' ') return;
						event.preventDefault();
						onselect(box);
					}}
				/>
			{/if}
		{/each}
	</svg>
{/if}
{#each individuals as box, index (index)}
	{const names = $derived(box.identity ? identityNames(box.identity) : [])}
	{const sure = $derived(box.identity?.name != null)}
	{const x = $derived(((box.x1 + box.x2) / 2) * fit.scale)}
	{const middle = $derived(((box.y1 + box.y2) / 2) * fit.scale)}
	{const y = $derived(
		Math.min(Math.max(middle, pill / 2), frame.image.height * fit.scale - pill / 2)
	)}
	{const onLeft = $derived(nameOnLeft(box, frame.image.width, (widths[index] ?? 0) / fit.scale))}
	<!-- From the picture's side to the dot: the name, then a line as long as from the individual's
		side to its middle, which gives way where the name has no room. -->
	<div
		class={['absolute flex -translate-y-1/2 items-center', onLeft || 'flex-row-reverse']}
		style:left="{fit.left + (onLeft ? 0 : x)}px"
		style:width="{onLeft ? x : frame.image.width * fit.scale - x}px"
		style:top="{fit.top + y}px"
		style:height="{pill}px"
		title={detectionBoxLabel(box)}
	>
		{#if names.length}
			<span class="min-w-0 flex-auto"></span>
			{#if box.identity && onselect}
				<!-- While naming, the individual itself is the button people reach by keyboard and
					its name a bigger target. Otherwise its name is the only button. -->
				<button
					type="button"
					tabindex={naming ? -1 : 0}
					aria-hidden={naming ? 'true' : undefined}
					aria-label={naming ? undefined : `Name ${detectionBoxLabel(box)}`}
					class="pointer-events-auto z-20 flex flex-none cursor-pointer"
					onclick={() => onselect(box)}
				>
					{@render name(box, names, index)}
				</button>
			{:else}
				{@render name(box, names, index)}
			{/if}
			<span
				class="h-0.75 min-w-0 bg-white shadow-[0_0_0_1px_var(--color-neutral-900)]"
				style:flex="0 1 {onLeft ? x - box.x1 * fit.scale : box.x2 * fit.scale - x}px"
			></span>
		{:else}
			<span class="flex-auto"></span>
		{/if}
		<span
			class={[
				'flex-none rounded-full shadow-[0_0_0_2px_white,0_0_0_3px_var(--color-neutral-900)]',
				small ? 'size-2' : 'size-2.5',
				onLeft ? '-mr-1' : '-ml-1',
				!names.length ? 'bg-white' : sure ? 'bg-blue-600' : 'bg-amber-400'
			]}
		></span>
	</div>
{/each}
