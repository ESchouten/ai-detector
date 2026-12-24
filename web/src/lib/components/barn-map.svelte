<script lang="ts">
	import { Cctv, DoorOpen } from '@lucide/svelte';
	import { fade } from 'svelte/transition';
	import { resolve } from '$app/paths';
	import type { LiveBox, LiveFrame } from '#lib/generated/contract.ts';
	import {
		apart,
		onMap,
		whereabouts,
		type BarnMap,
		type Point,
		type Whereabouts
	} from '#lib/barn-map.ts';
	import { detectionBoxLabel, identityLabel } from '#lib/live-boxes.ts';
	import { live } from './camera-detections.svelte';
	import IdentityPill, { pillSize } from './identity-pill.svelte';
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
	let everyone = $state.raw<Whereabouts[]>([]);
	let exits = $state.raw<{ name: string; at: Point }[]>([]);
	let width = $state(0);
	// The map itself is read again now and then, which is no reason to begin anew.
	const ids = $derived(map.cameras.map(({ id }) => id).join(' '));

	$effect(() => {
		const frames: Record<string, LiveFrame[]> = {};
		const releases = ids.split(' ').map((id) => live.onFrames(id, (value) => (frames[id] = value)));
		const timer = setInterval(() => {
			everyone = whereabouts(map, Object.values(frames).flat());
			exits = map.cameras
				.flatMap(({ id, view, exits }) => {
					const image = frames[id].at(0)?.image;
					if (!image) return [];
					return exits.flatMap(({ name, at: [x, y] }) => {
						const place = onMap(view, [x * image.width, y * image.height], image, map.level);
						return place ? [{ name, at: place.at }] : [];
					});
				}) // Two cameras may see individuals come out of one place.
				.filter(({ name }, index, all) => all.findIndex((one) => one.name === name) === index);
		}, STEP);

		return () => {
			clearInterval(timer);
			for (const release of releases) release();
		};
	});

	const small = $derived(width < 480);
	const places = $derived(
		apart(
			map,
			everyone.map(({ at, box }) => {
				const label = identityLabel(box.identity);
				const [wide, high] = label === null ? [12, 12] : pillSize(label, small);
				const metre = width / map.width;
				return { at, size: [(wide + 2) / metre, (high + 2) / metre] };
			})
		)
	);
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
		bind:clientWidth={width}
		style:width="min(100cqw, {(100 * map.width) / map.height}cqh)"
		style:aspect-ratio="{map.width} / {map.height}"
	>
		<img
			src={resolve(`streams/maps/${map.kind}/${map.picture}`) + `?drawn=${map.drawn}`}
			alt="The floor that these cameras see, from above"
			class="absolute inset-0 size-full opacity-70"
		/>
		{#each exits as { name, at } (name)}
			<div class="absolute -translate-1/2" style:left={across(at[0])} style:top={down(at[1])}>
				{@render sign(DoorOpen, name)}
			</div>
		{/each}
		{#each map.cameras as { id, name, view } (id)}
			<a
				href={resolve(`streams/${encodeURIComponent(id)}`)}
				class="absolute -translate-1/2"
				style:left={across(view.x)}
				style:top={down(view.y)}
			>
				{@render sign(Cctv, name)}
			</a>
		{/each}
		{#each everyone as { key, box }, index (key)}
			<button
				type="button"
				transition:fade={{ duration: STEP }}
				class="absolute flex -translate-1/2 cursor-pointer rounded-full transition-[left,top] ease-linear"
				style:transition-duration="{STEP}ms"
				style:left={across(places[index][0])}
				style:top={down(places[index][1])}
				disabled={!box.identity}
				aria-label={detectionBoxLabel(box)}
				onclick={() => onpill(box)}
			>
				{#if box.identity && identityLabel(box.identity) !== null}
					<IdentityPill identity={box.identity} {small} selected={stands(box)} />
				{:else}
					<span
						class={[
							'size-2.5 rounded-full bg-white/80',
							stands(box) ? 'ring-3 ring-white' : 'ring-1 ring-black/60'
						]}
					></span>
				{/if}
			</button>
		{/each}
	</div>
</div>
