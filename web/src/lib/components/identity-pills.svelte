<script lang="ts">
	import { Check } from '@lucide/svelte';
	import {
		detectionBoxLabel,
		identityLabel,
		pillAnchor,
		showsPill,
		type DetectionBox,
		type LivePreviewFrame
	} from '$lib/live-preview';
	let {
		frame,
		width,
		height,
		onselect,
		naming,
		selected
	}: {
		frame: LivePreviewFrame;
		/** The overlay's size; the picture is fitted inside it, as the boxes are. */
		width: number;
		height: number;
		/** Makes the pills buttons, for naming who they are. */
		onselect?: (box: DetectionBox) => void;
		/** While naming, the outlines are buttons too. */
		naming: boolean;
		/** The sighting being named; its pill stands out. */
		selected?: string;
	} = $props();
	const scale = $derived(Math.min(width / frame.image.width, height / frame.image.height));
	const left = $derived((width - frame.image.width * scale) / 2);
	const top = $derived((height - frame.image.height * scale) / 2);
	const small = $derived(frame.image.width * scale < 480);
	// Nearer individuals are lower in the picture; their pills go on top.
	const pills = $derived(
		frame.boxes
			.filter(showsPill)
			.map((box) => ({ box, anchor: pillAnchor(box) }))
			.sort((a, b) => a.anchor[1] - b.anchor[1])
	);
</script>

{#snippet pill(box: DetectionBox, flipped: boolean, chosen: boolean)}
	<!-- Recognised or given a name, or only guessed from a likeness. -->
	{@const recognised = box.identity !== null && box.identity.name !== null}
	<svg
		viewBox="0 0 20 10"
		class={[
			'absolute bottom-0',
			small ? 'h-2 w-4' : 'h-2.5 w-5',
			flipped ? 'right-0 -scale-x-100' : 'left-0',
			!flipped ? 'fill-white' : recognised ? 'fill-blue-600' : 'fill-amber-400'
		]}
		aria-hidden="true"
	>
		<polygon points="0,10 9,0 19,2" />
	</svg>
	<span
		class={[
			'flex overflow-hidden rounded-full leading-none font-semibold',
			small ? 'mb-1.5 h-5 text-[0.6875rem]' : 'mb-2 h-7 text-sm',
			flipped ? 'mr-1.5' : 'ml-1.5',
			chosen && 'ring-2 ring-white'
		]}
	>
		<span
			class={[
				'flex items-center bg-white text-neutral-800 tabular-nums',
				small ? 'px-1.5' : 'px-2.5'
			]}>{identityLabel(box.identity)?.replace(/\?$/, '')}</span
		>
		<span
			class={[
				'flex items-center justify-center',
				small ? 'min-w-5 px-1' : 'min-w-7 px-1.5',
				recognised ? 'bg-blue-600 text-white' : 'bg-amber-400 text-neutral-900'
			]}
		>
			{#if recognised}
				<Check class={small ? 'size-3' : 'size-4'} strokeWidth={3} />
			{:else}
				<span class="font-bold">?</span>
			{/if}
		</span>
	</span>
{/snippet}

{#each pills as { box, anchor: [x, y] }, index (index)}
	{#if box.identity}
		{@const flipped = x > frame.image.width * 0.75}
		{@const chosen = box.identity.sighting === selected}
		{@const place = [
			'absolute flex -translate-y-full drop-shadow-md',
			flipped && '-translate-x-full'
		]}
		{#if onselect}
			<!-- While naming, the outline is the button people reach by keyboard and the pill a bigger
				target. Otherwise the pill is the only button, above a link that covers the picture. -->
			<button
				type="button"
				tabindex={naming ? -1 : 0}
				aria-hidden={naming ? 'true' : undefined}
				aria-label={naming ? undefined : `Name ${detectionBoxLabel(box)}`}
				class={[...place, 'pointer-events-auto z-20 cursor-pointer']}
				style:left="{left + x * scale}px"
				style:top="max({top + y * scale}px, {small ? 1.75 : 2.5}rem)"
				onclick={() => onselect(box)}
			>
				{@render pill(box, flipped, chosen)}
			</button>
		{:else}
			<div
				class={place}
				style:left="{left + x * scale}px"
				style:top="max({top + y * scale}px, {small ? 1.75 : 2.5}rem)"
				title={detectionBoxLabel(box)}
			>
				{@render pill(box, flipped, chosen)}
			</div>
		{/if}
	{/if}
{/each}
