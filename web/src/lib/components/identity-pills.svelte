<script lang="ts">
	import { Check } from '@lucide/svelte';
	import {
		detectionBoxLabel,
		identityLabel,
		pillAnchor,
		showsPill,
		type DetectionBox,
		type LivePreviewFrame,
		type OverlayMode
	} from '$lib/live-preview';
	let {
		frame,
		width,
		height,
		onselect,
		naming,
		selected,
		mode = 'full'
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
		mode?: OverlayMode;
	} = $props();
	const scale = $derived(Math.min(width / frame.image.width, height / frame.image.height));
	const left = $derived((width - frame.image.width * scale) / 2);
	const top = $derived((height - frame.image.height * scale) / 2);
	const small = $derived(frame.image.width * scale < 480);
	const compact = $derived(mode === 'compact' || mode === 'recognised');
	// Nearer individuals are lower in the picture; their pills go on top.
	// In compact modes, nudge colliding pills vertically so crowded pens stay readable.
	const pills = $derived.by(() => {
		if (mode === 'off') return [];
		const base = frame.boxes
			.filter((box) => {
				if (!showsPill(box)) return false;
				if (mode === 'recognised') return box.identity !== null && box.identity.name !== null;
				return true;
			})
			.map((box) => ({ box, anchor: pillAnchor(box) }))
			.sort((a, b) => a.anchor[1] - b.anchor[1]);
		if (!compact) {
			return base.map(({ box, anchor: [x, y] }) => ({
				box,
				px: left + x * scale,
				py: top + y * scale,
				flipped: x > frame.image.width * 0.75
			}));
		}
		const placed: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
		const chipH = small ? 18 : 21;
		const minY = top + chipH + 4;
		const maxY = top + frame.image.height * scale - 4;
		return base.map(({ box, anchor: [x, y] }) => {
			const textLen = (identityLabel(box.identity)?.length ?? 2) + 1;
			const chipW = Math.max(34, textLen * (small ? 7 : 8) + 16);
			const px = left + x * scale;
			const flipped = x > frame.image.width * 0.75;
			const x1 = flipped ? px - chipW : px;
			const x2 = x1 + chipW;
			let py = Math.max(minY, Math.min(maxY, top + y * scale));
			const overlaps = (cy: number) =>
				placed.some(
					(other) => x1 < other.x2 && x2 > other.x1 && cy - chipH < other.y2 && cy > other.y1
				);
			if (overlaps(py)) {
				for (const step of [-1, 1, -2, 2, -3, 3]) {
					const candidate = Math.max(minY, Math.min(maxY, py + step * (chipH + 2)));
					if (!overlaps(candidate)) {
						py = candidate;
						break;
					}
				}
			}
			placed.push({ x1, y1: py - chipH, x2, y2: py });
			return { box, px, py, flipped };
		});
	});
</script>

{#snippet pill(box: DetectionBox, flipped: boolean, chosen: boolean)}
	<!-- Recognised or given a name, or only guessed from a likeness. -->
	{@const recognised = box.identity !== null && box.identity.name !== null}
	{#if compact}
		<span
			class={[
				'flex items-center gap-1 rounded-full border leading-none font-semibold backdrop-blur-[1px]',
				small ? 'h-[18px] px-1.5 text-[10px]' : 'h-[21px] px-1.5 text-[11px]',
				recognised
					? 'border-blue-400/70 bg-blue-600/80 text-white'
					: 'border-amber-300/60 bg-neutral-950/65 text-amber-200',
				chosen && 'ring-2 ring-white'
			]}
		>
			<span class="tabular-nums">{identityLabel(box.identity)?.replace(/\?$/, '')}</span>
			{#if recognised}
				<Check class={small ? 'size-2.5' : 'size-3'} strokeWidth={3} />
			{:else}
				<span class="font-bold opacity-85">?</span>
			{/if}
		</span>
	{:else}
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
	{/if}
{/snippet}

{#each pills as { box, px, py, flipped }, index (index)}
	{#if box.identity}
		{@const chosen = box.identity.sighting === selected}
		{@const place = [
			'absolute flex -translate-y-full',
			!compact && 'drop-shadow-md',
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
				style:left="{px}px"
				style:top={compact ? `${py}px` : `max(${py}px, ${small ? 1.75 : 2.5}rem)`}
				onclick={() => onselect(box)}
			>
				{@render pill(box, flipped, chosen)}
			</button>
		{:else}
			<div
				class={place}
				style:left="{px}px"
				style:top={compact ? `${py}px` : `max(${py}px, ${small ? 1.75 : 2.5}rem)`}
				title={detectionBoxLabel(box)}
			>
				{@render pill(box, flipped, chosen)}
			</div>
		{/if}
	{/if}
{/each}
