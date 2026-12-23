<script lang="ts" module>
	import { resolve } from '$app/paths';
	import type { RecordingAddress } from '#lib/detections.ts';

	/** Media keeps its original archive location, whatever the current review says. */
	export function recordingMedia(
		entry: RecordingAddress,
		resource: 'best.jpg' | 'video.mp4'
	): string {
		return resolve(
			`detections/${[entry.type, entry.archiveStage, entry.timestamp, resource].map(encodeURIComponent).join('/')}`
		);
	}
</script>

<script lang="ts">
	import { ChevronLeft, ChevronRight, Trash2 } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import * as AlertDialog from '#lib/components/ui/alert-dialog/index.ts';
	import { Button, buttonVariants } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import Pill from '#lib/components/pill.svelte';
	import {
		categoryOf,
		detectionKey,
		recordingVerdict,
		type Categories,
		type Detection
	} from '#lib/detections.ts';
	import { clipLength, dayHeading, percent, timeOfDay } from '#lib/format.ts';
	import { removeDetection } from '#lib/remote/detections.remote.ts';
	import RecordingIndividuals from './recording-individuals.svelte';
	import ReviewButtons from './review-buttons.svelte';

	// One recording at a time, with the neighbours a key press away.
	let {
		showRejectionSource = false,
		entries,
		selected = $bindable(),
		categories,
		onReview,
		onRemove
	}: {
		showRejectionSource?: boolean;
		entries: Detection[];
		/** Key of the open recording, or null when closed. */
		selected: string | null;
		categories: Categories;
		onReview: (entry: Detection) => void;
		onRemove: (entry: Detection) => void;
	} = $props();
	let confirmRemove = $state(false);
	let removing = $state(false);

	async function remove(entry: Detection) {
		// The viewer moves on to the next recording, which must not inherit the question.
		confirmRemove = false;
		removing = true;
		try {
			const { type, archiveStage, timestamp } = entry;
			await removeDetection({ type, archiveStage, timestamp });
			onRemove(entry);
			toast.success('Recording deleted');
		} catch {
			toast.error('Could not delete the recording. Please try again.');
		} finally {
			removing = false;
		}
	}
	const index = $derived(entries.findIndex((entry) => detectionKey(entry) === selected));
	const entry = $derived(index >= 0 ? entries[index] : undefined);
	const verdict = $derived(entry ? recordingVerdict(entry, showRejectionSource) : null);
	// A review can move the recording out of the current filter; remember where it was.
	let position = $state(0);
	$effect(() => {
		if (index >= 0) position = index;
		else if (selected !== null)
			selected = entries.length
				? detectionKey(entries[Math.min(position, entries.length - 1)])
				: null;
	});

	function step(offset: number) {
		const next = entries[index + offset];
		if (next) selected = detectionKey(next);
	}
	function keydown(event: KeyboardEvent) {
		if (event.key === 'ArrowLeft') step(-1);
		else if (event.key === 'ArrowRight') step(1);
		else return;
		event.preventDefault();
	}
</script>

<Dialog.Root
	open={selected !== null}
	onOpenChange={(open) => {
		if (!open) selected = null;
	}}
>
	<Dialog.Content
		class="flex max-h-[100dvh] flex-col gap-0 overflow-hidden p-0 sm:max-w-4xl"
		onkeydown={keydown}
	>
		{#if entry}
			<Dialog.Header class="gap-1 px-5 pt-5 pr-12 pb-4 text-left">
				<Dialog.Title class="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 text-base">
					<span class="tabular-nums">
						{dayHeading(entry.timestamp.slice(0, 10))}, {timeOfDay(entry.start)}
					</span>
					{const category = $derived(categoryOf(categories, entry.type))}
					<Pill tone="category" seed={category.seed}>{category.name}</Pill>
					{#if verdict?.failure}<Pill tone="warn">AI check failed</Pill>{/if}
				</Dialog.Title>
				<Dialog.Description>
					<span class="flex flex-wrap gap-x-1">
						{#if verdict}<span>{verdict.source}</span><span aria-hidden="true">·</span>{/if}
						{#if verdict?.original}<span>{verdict.original}</span><span aria-hidden="true">
								·
							</span>{/if}
						<span>{percent(entry.confidence)} confidence</span>
						<span aria-hidden="true">·</span>
						<span>{clipLength(entry.duration)}</span>
					</span>
					{#if verdict?.failure}<span class="block break-words">{verdict.failure}</span>{/if}
				</Dialog.Description>
			</Dialog.Header>
			{#key selected}
				<video
					class="max-h-[62dvh] min-h-0 w-full flex-1 bg-media"
					controls
					autoplay
					muted
					playsinline
					poster={recordingMedia(entry, 'best.jpg')}
				>
					<source src={recordingMedia(entry, 'video.mp4')} type="video/mp4" />
					Your browser cannot play this video.
				</video>
				{#if entry.individuals_error}
					<div class="px-5 pt-4 text-sm text-muted-foreground">
						<p>Names could not be given to this recording.</p>
						<p class="mt-0.5 text-xs break-words">{entry.individuals_error}</p>
					</div>
				{/if}
				{#if entry.individuals?.length}
					<!-- The video does not wait for their pictures. -->
					<svelte:boundary>
						<RecordingIndividuals individuals={entry.individuals} />
						{#snippet pending()}{/snippet}
						{#snippet failed()}{/snippet}
					</svelte:boundary>
				{/if}
			{/key}
			<div class="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
				<div class="flex items-center gap-1.5">
					<Button
						variant="outline"
						size="icon-sm"
						disabled={index <= 0}
						onclick={() => step(-1)}
						aria-label="Newer recording"
						title="Newer (←)"
					>
						<ChevronLeft aria-hidden="true" />
					</Button>
					<Button
						variant="outline"
						size="icon-sm"
						disabled={index >= entries.length - 1}
						onclick={() => step(1)}
						aria-label="Older recording"
						title="Older (→)"
					>
						<ChevronRight aria-hidden="true" />
					</Button>
					<span class="pl-1.5 text-xs text-muted-foreground tabular-nums">
						{index + 1} of {entries.length}
					</span>
				</div>
				<div class="flex items-center gap-2">
					<ReviewButtons {entry} {onReview} labels />
					<AlertDialog.Root bind:open={confirmRemove}>
						<AlertDialog.Trigger
							class={buttonVariants({ variant: 'ghost', size: 'icon-sm' })}
							disabled={removing}
							aria-label="Delete recording"
							title="Delete recording"
						>
							<Trash2 aria-hidden="true" />
						</AlertDialog.Trigger>
						<AlertDialog.Content>
							<AlertDialog.Header>
								<AlertDialog.Title>Delete this recording?</AlertDialog.Title>
								<AlertDialog.Description>
									Its pictures and video are removed from this computer and cannot be brought back.
								</AlertDialog.Description>
							</AlertDialog.Header>
							<AlertDialog.Footer>
								<AlertDialog.Cancel>Cancel</AlertDialog.Cancel>
								<AlertDialog.Action
									class={buttonVariants({ variant: 'destructive' })}
									onclick={() => remove(entry)}
								>
									Delete recording
								</AlertDialog.Action>
							</AlertDialog.Footer>
						</AlertDialog.Content>
					</AlertDialog.Root>
				</div>
			</div>
		{/if}
	</Dialog.Content>
</Dialog.Root>
