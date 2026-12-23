<script lang="ts">
	import { Cctv, DoorOpen } from '@lucide/svelte';
	import { fade } from 'svelte/transition';
	import { resolve } from '$app/paths';
	import type { LiveBox } from '$lib/generated/contract.js';
	import { badgeHue } from '$lib/badge-colors';
	import {
		Facings,
		onMap,
		whereabouts,
		type BarnMap,
		type Point,
		type Whereabouts
	} from '$lib/barn-map';
	import { detectionBoxLabel, type CameraOverlayFrame } from '$lib/live-preview';
	import { overlays } from './camera-detections.svelte';
	// The floor that several cameras share, seen from above, with who is where on it now.
	let {
		map,
		onpill,
		selected
	}: {
		map: BarnMap;
		onpill: (box: LiveBox) => void;
		/** The sighting being named; it stands out. */
		selected?: string;
	} = $props();
	/** Everyone moves on in one go, for as long as it takes until the next. */
	const STEP = 1_000;
	let everyone = $state.raw<(Whereabouts & { facing: number | null })[]>([]);
	let exits = $state.raw<{ name: string; at: Point }[]>([]);
	// The map itself is read again now and then, which is no reason to begin anew.
	const ids = $derived(map.cameras.map(({ id }) => id).join(' '));

	$effect(() => {
		const frames: Record<string, CameraOverlayFrame[]> = {};
		const releases = ids
			.split(' ')
			.map((id) => overlays.subscribe(id, (value) => (frames[id] = value)));
		const facings = new Facings();
		const timer = setInterval(() => {
			everyone = whereabouts(map, Object.values(frames).flat()).map((one) => ({
				...one,
				facing: one.name === null ? null : facings.of(one.name, one.at, map.size)
			}));
			exits = map.cameras
				.flatMap(({ id, view, exits }) => {
					const image = frames[id].at(0)?.image;
					if (!image) return [];
					return exits.flatMap(({ name, at: [x, y] }) => {
						const place = onMap(view, [x * image.width, y * image.height], image, map.level);
						return place ? [{ name, at: place.at }] : [];
					});
				})
				// Two cameras may see individuals come out of one place.
				.filter(({ name }, index, all) => all.findIndex((one) => one.name === name) === index);
		}, STEP);
		return () => {
			clearInterval(timer);
			for (const release of releases) release();
		};
	});

	const stands = (box: LiveBox) => !!selected && box.identity?.sighting === selected;
	const across = (metres: number) => `${(100 * metres) / map.width}%`;
	const down = (metres: number) => `${(100 * metres) / map.height}%`;
</script>

{#snippet sign(Icon: typeof Cctv, label: string)}
	<span
		class="flex items-center gap-1 rounded-full bg-black/70 px-1.5 py-0.5 text-[0.6875rem] whitespace-nowrap"
	>
		<Icon class="size-3.5" aria-hidden="true" /><span class="@max-lg:sr-only">{label}</span>
	</span>
{/snippet}

<div
	class="@container-[size] flex aspect-video max-h-[60svh] w-full items-center justify-center overflow-hidden rounded-xl bg-media text-media-foreground"
>
	<div
		class="relative"
		style:width="min(100cqw, {(100 * map.width) / map.height}cqh)"
		style:aspect-ratio="{map.width} / {map.height}"
	>
		<img
			src={resolve(`/streams/maps/${map.picture}`) + `?drawn=${map.drawn}`}
			alt="The floor that these cameras see, from above"
			class="absolute inset-0 size-full opacity-70"
		/>
		{#each exits as { name, at } (name)}
			<div class="absolute -translate-1/2" style:left={across(at[0])} style:top={down(at[1])}>
				{@render sign(DoorOpen, name)}
			</div>
		{/each}
		{#each map.cameras as { id, label, view } (id)}
			<a
				href={resolve(`/streams/${encodeURIComponent(id)}`)}
				class="absolute -translate-1/2"
				style:left={across(view.x)}
				style:top={down(view.y)}
			>
				{@render sign(Cctv, label)}
			</a>
		{/each}
		{#each everyone as { key, name, at, box, facing } (key)}
			<div
				transition:fade={{ duration: STEP }}
				class="absolute transition-[left,top] ease-linear"
				style:transition-duration="{STEP}ms"
				style:left={across(at[0])}
				style:top={down(at[1])}
				style:width="max(1.75rem, {across(map.size * 1.5)})"
			>
				<button
					type="button"
					class="absolute flex w-full -translate-1/2 cursor-pointer items-center justify-center rounded-full"
					disabled={!box.identity}
					aria-label={detectionBoxLabel(box)}
					onclick={() => onpill(box)}
				>
					{#if name === null}
						<span
							class={[
								'size-2.5 rounded-full bg-white/80',
								stands(box) ? 'ring-3 ring-white' : 'ring-1 ring-black/60'
							]}
						></span>
					{:else}
						<svg
							viewBox="-1.25 -0.5 2.5 1"
							class={[
								'w-full fill-current transition-[rotate]',
								stands(box) ? 'stroke-white' : 'stroke-black/60'
							]}
							style:transition-duration="{STEP}ms"
							style:rotate="{facing ?? 0}rad"
							style:color="oklch(0.72 0.14 {badgeHue(name)})"
							stroke-width="0.06"
							aria-hidden="true"
						>
							{#if facing === null}
								<circle r="0.42" />
							{:else}
								<ellipse cx="0.85" rx="0.34" ry="0.18" />
								<rect x="-1.15" y="-0.4" width="1.85" height="0.8" rx="0.36" />
							{/if}
						</svg>
						<span class="absolute text-xs font-bold whitespace-nowrap text-shadow-sm">{name}</span>
					{/if}
				</button>
			</div>
		{/each}
	</div>
</div>
