<script lang="ts">
	import { ArrowUp, CircleDashed, Film, ThumbsDown, ThumbsUp } from '@lucide/svelte';
	import * as v from 'valibot';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import { Skeleton } from '#lib/components/ui/skeleton/index.ts';
	import {
		getDetectionPage,
		getTypes,
		getCategories,
		getDetectionReviews
	} from '#lib/remote/detections.remote.ts';
	import { getIndividualKinds } from '#lib/remote/identities.remote.ts';
	import { individualNameInput } from '#lib/individuals.ts';
	import { wordsFor, wordsForAll } from '#lib/kinds.ts';
	import { STAGES } from '#lib/schema.ts';
	import {
		categoryOf,
		detectionKey,
		mergeDetections,
		reviewedStage,
		stageLabel,
		type Detection
	} from '#lib/detections.ts';
	import type { ManualReview } from '#lib/generated/contract.ts';
	import { errorMessage } from '#lib/remote-calls.ts';
	import { resolve } from '$app/paths';
	import { onMount, untrack } from 'svelte';
	import ExportRecordings from '#lib/components/export-recordings.svelte';
	import FilterChips from '#lib/components/filter-chips.svelte';
	import MonitoringBanner from '#lib/components/monitoring-banner.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import ProviderBanner from '#lib/components/provider-banner.svelte';
	import { dayHeading, plural } from '#lib/format.ts';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import type { Attachment } from 'svelte/attachments';
	import ExportIdentities from './export-identities.svelte';
	import NamedIdentities from './named-identities.svelte';
	import RecordingCard from './recording-card.svelte';
	import RecordingViewer from '#lib/components/recording-viewer.svelte';
	import { SvelteMap, SvelteURLSearchParams } from 'svelte/reactivity';

	const PAGE_SIZE = 24;
	// The thumbs a recording shows for the same result.
	const stageIcons = {
		approved: { icon: ThumbsUp, iconClass: 'fill-current text-success-foreground' },
		rejected: { icon: ThumbsDown, iconClass: 'fill-current text-danger-foreground' },
		unvalidated: { icon: CircleDashed }
	};

	const type = $derived(page.url.searchParams.get('type') || undefined);
	const stage = $derived(STAGES.find((value) => value === page.url.searchParams.get('stage')));
	const individual = $derived.by(() => {
		const parsed = v.safeParse(individualNameInput, page.url.searchParams.get('individual') ?? '');
		return parsed.success ? parsed.output : undefined;
	});
	/** The kind of individual that is, since two kinds can share a name. */
	const kind = $derived((individual && page.url.searchParams.get('kind')) || undefined);
	const filtered = $derived(Boolean(type || stage || individual));
	// The named identities are listed beside the categories: `show=identities`. A category is a
	// folder's name, which holds no slash.
	const IDENTITIES = '/identities';
	const identities = $derived(page.url.searchParams.get('show') === 'identities');
	const [types, categories, kinds] = $derived(
		await Promise.all([getTypes(), getCategories(), getIndividualKinds()])
	);
	const followed = $derived(kinds.filter(({ followed }) => followed));

	let entries = $state<Detection[]>([]);
	let isLoading = $state(true);
	let hasMore = $state(true);
	let nextOffset = $state(0);
	let failure = $state<string | null>(null);
	let requestVersion = 0;
	let reviewVersion = 0;
	let hasNewRecordings = $state(false);
	let refreshError = $state(false);
	let archiveWarnings = $state(0);
	let viewing = $state<string | null>(null);

	const detectionsByDay = $derived.by(() => {
		const days = new SvelteMap<string, Detection[]>();
		for (const detection of entries) {
			const day = detection.timestamp.split('T')[0];
			days.set(day, [...(days.get(day) ?? []), detection]);
		}
		return [...days];
	});

	// Loaded recordings take the review found for them; undefined leaves one as it is. A
	// recording that no longer matches the stage filter leaves the list.
	function applyReviews(reviewFor: (entry: Detection) => ManualReview | null | undefined) {
		const before = entries.length;
		entries = entries
			.map((entry) => {
				const review = reviewFor(entry);
				if (review === undefined) return entry;
				return { ...entry, review, stage: reviewedStage(entry.archiveStage, review) };
			})
			.filter((entry) => !stage || entry.stage === stage);
		nextOffset -= before - entries.length;
	}

	function reviewed(updated: Detection) {
		reviewVersion += 1;
		applyReviews((entry) =>
			detectionKey(entry) === detectionKey(updated) ||
			(updated.event_id && entry.event_id === updated.event_id)
				? updated.review
				: undefined
		);
	}

	function removed(gone: Detection) {
		reviewVersion += 1;
		entries = entries.filter((entry) => detectionKey(entry) !== detectionKey(gone));
		nextOffset -= 1;
	}

	async function loadNextPage(reset = false, filters = { type, stage, individual, kind }) {
		if (!reset && (isLoading || !hasMore)) {
			return;
		}

		if (reset) {
			requestVersion += 1;
			hasNewRecordings = false;
			entries = [];
			nextOffset = 0;
			hasMore = true;
		}
		const version = requestVersion;

		isLoading = true;
		failure = null;

		try {
			const query = getDetectionPage({
				...filters,
				offset: reset ? 0 : nextOffset,
				limit: PAGE_SIZE
			});
			await query.refresh();
			const result = await query;

			if (version !== requestVersion) {
				return;
			}

			archiveWarnings = result.warnings;
			const current = new Set(entries.map(detectionKey));
			entries = reset
				? result.items
				: [...entries, ...result.items.filter((entry) => !current.has(detectionKey(entry)))];
			nextOffset = result.nextOffset;
			hasMore = result.hasMore;
		} catch (cause) {
			if (version === requestVersion) {
				failure = errorMessage(cause, 'Failed to load recordings.');
			}
		} finally {
			if (version === requestVersion) {
				isLoading = false;
			}
		}
	}

	async function refreshRecordings() {
		if (isLoading || document.visibilityState !== 'visible') return;
		const version = requestVersion;
		const reviewsVersion = reviewVersion;
		try {
			// Refresh loaded recordings too, including those below the first page, without replacing media.
			const reviews = [];
			for (let offset = 0; offset < entries.length; offset += 100) {
				const addresses = entries
					.slice(offset, offset + 100)
					.map(({ type, archiveStage, timestamp }) => ({ type, archiveStage, timestamp }));
				const query = getDetectionReviews(addresses);
				await query.refresh();
				reviews.push(...(await query));
			}
			const query = getDetectionPage({
				type,
				stage,
				individual,
				kind,
				offset: 0,
				limit: PAGE_SIZE
			});
			await query.refresh();
			const result = await query;
			if (version !== requestVersion || reviewsVersion !== reviewVersion) return;
			const byAddress = new Map(reviews.map((entry) => [detectionKey(entry), entry.review]));
			applyReviews((entry) => byAddress.get(detectionKey(entry)));
			const current = new Set(entries.map(detectionKey));
			const added = result.items.filter((item) => !current.has(detectionKey(item)));
			refreshError = false;
			if (!added.length) return;
			const overlaps = result.items.some((item) => current.has(detectionKey(item)));
			// Do not move recordings under someone who is watching or has scrolled down.
			if (viewing !== null || window.scrollY > 80 || (entries.length > 0 && !overlaps)) {
				hasNewRecordings = true;
				return;
			}
			entries = mergeDetections(result.items, entries);
			nextOffset += added.length;
			hasMore ||= result.hasMore;
			await getTypes().refresh();
		} catch {
			// A refresh overtaken by new filters or a review says nothing about what is shown now.
			if (version === requestVersion && reviewsVersion === reviewVersion) refreshError = true;
		}
	}

	onMount(() => {
		let active = true;
		let timer: ReturnType<typeof setTimeout>;
		async function refresh() {
			if (!identities) await refreshRecordings();
			if (active) timer = setTimeout(refresh, 10000);
		}
		timer = setTimeout(refresh, 10000);
		return () => {
			active = false;
			clearTimeout(timer);
		};
	});

	async function updateSearchParams(
		type?: string,
		stage?: string,
		show?: string,
		individual?: string
	) {
		const searchParams = new SvelteURLSearchParams(page.url.search);
		const filters = { type, stage, show, individual, kind: individual && kind };
		for (const [name, value] of Object.entries(filters)) {
			if (value) searchParams.set(name, value);
			else searchParams.delete(name);
		}
		const search = searchParams.toString();
		const next = resolve(`detections${search ? `?${search}` : ''}`);

		if (next !== `${page.url.pathname}${page.url.search}`)
			await goto(next, { replace: true, reset: false });
	}

	const infiniteTrigger: Attachment = (node) => {
		const shouldLoadMore = () =>
			window.scrollY > 0 || document.documentElement.scrollHeight <= window.innerHeight + 32;

		const observer = new IntersectionObserver(
			([entry]) => {
				if (entry?.isIntersecting && shouldLoadMore()) {
					void loadNextPage();
				}
			},
			{ rootMargin: '200px 0px' }
		);

		observer.observe(node);

		return () => observer.disconnect();
	};

	$effect(() => {
		const filters = { type, stage, individual, kind };
		if (identities) {
			untrack(() => {
				entries = [];
				hasNewRecordings = false;
				failure = null;
				isLoading = false;
			});
		} else untrack(() => void loadNextPage(true, filters));
		return () => {
			requestVersion += 1;
		};
	});
</script>

<section class="page">
	<PageHeader title="Recordings">
		{#snippet actions()}
			{#if identities}
				<ExportIdentities />
			{:else}
				<ExportRecordings
					{type}
					category={type && categoryOf(categories, type).name}
					{stage}
					{individual}
					{kind}
				/>
			{/if}
		{/snippet}
	</PageHeader>
	<MonitoringBanner />
	<ProviderBanner />

	{#if archiveWarnings}
		<p role="status" class="flex flex-wrap items-center gap-3 text-sm text-danger-foreground">
			{plural(archiveWarnings, [
				'One recording could not be read. The others are shown below.',
				'# recordings could not be read. The others are shown below.'
			])}

			<Button href={resolve('logs/diagnostics')} variant="outline" size="sm" download>
				Download diagnostics
			</Button>
		</p>
	{/if}

	<div class="flex flex-col gap-2.5 md:flex-row md:flex-wrap md:items-center md:justify-between">
		{#if followed.length || types.length > 1 || (!identities && individual)}
			<div class="flex flex-col gap-2.5 md:flex-row md:flex-wrap md:items-center">
				{#if followed.length || types.length > 1}
					<FilterChips
						label="Category"
						value={identities ? IDENTITIES : type}
						options={[
							...types.map((value) => ({ value, label: categoryOf(categories, value).name })),
							...(followed.length
								? [{ value: IDENTITIES, label: wordsForAll(page.data.kinds, followed).title }]
								: [])
						]}
						onChange={(value) =>
							value === IDENTITIES
								? updateSearchParams(undefined, undefined, 'identities')
								: updateSearchParams(value, stage, undefined, individual)}
					/>
				{/if}
				{#if !identities && individual}
					<FilterChips
						label="Individual"
						value={individual}
						options={[
							{ value: individual, label: wordsFor(page.data.kinds, kind).called(individual) }
						]}
						onChange={() => updateSearchParams(type, stage)}
					/>
				{/if}
			</div>
		{/if}
		{#if !identities}
			<FilterChips
				label="Review result"
				value={stage}
				options={STAGES.map((value) => ({ value, label: stageLabel(value), ...stageIcons[value] }))}
				onChange={(value) => updateSearchParams(type, value, undefined, individual)}
			/>
		{/if}
	</div>

	{#if hasNewRecordings}
		<div class="sticky top-16 z-20 flex justify-center md:top-4">
			<Button class="rounded-full shadow-md" size="sm" onclick={() => loadNextPage(true)}>
				<ArrowUp data-icon="inline-start" aria-hidden="true" />Show new recordings
			</Button>
		</div>
	{/if}
	{#if refreshError}
		<p role="status" class="text-sm text-muted-foreground">
			Could not check for new recordings. Retrying automatically.
		</p>
	{/if}

	{#if identities}
		<NamedIdentities />
	{:else if entries.length === 0 && isLoading}
		<div
			class="grid gap-x-4 gap-y-7 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4"
			aria-busy="true"
			aria-label="Loading recordings"
		>
			{#each { length: 8 }, index (index)}
				<div class="flex flex-col gap-2.5">
					<Skeleton class="aspect-video rounded-xl" />
					<Skeleton class="h-4 w-2/5" />
				</div>
			{/each}
		</div>
	{:else if detectionsByDay.length === 0 && !failure}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><Film aria-hidden="true" /></Empty.Media>
				<Empty.Title>
					{filtered ? 'Nothing matches these filters' : 'No recordings yet'}
				</Empty.Title>
				<Empty.Description>
					{filtered
						? 'Try changing or clearing the filters.'
						: 'When a detector sees something, the recording appears here and stays until you remove it.'}
				</Empty.Description>
			</Empty.Header>
			{#if filtered}
				<Empty.Content>
					<Button variant="outline" onclick={() => updateSearchParams()}>Show everything</Button>
				</Empty.Content>
			{/if}
		</Empty.Root>
	{:else}
		<div class="flex flex-col gap-9">
			{#each detectionsByDay as [day, recordings] (day)}
				<section class="flex flex-col gap-3.5" aria-label={dayHeading(day)}>
					<h2 class="flex items-baseline gap-2 text-sm font-semibold">
						{dayHeading(day)}
						<span class="font-normal text-muted-foreground tabular-nums">{recordings.length}</span>
					</h2>
					<div class="grid gap-x-4 gap-y-7 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
						{#each recordings as entry (detectionKey(entry))}
							<RecordingCard
								showRejectionSource={stage === 'rejected'}
								{entry}
								category={categoryOf(categories, entry.type)}
								onOpen={() => (viewing = detectionKey(entry))}
								onReview={reviewed}
							/>
						{/each}
					</div>
				</section>
			{/each}
		</div>
	{/if}

	{#if failure}
		<div class="flex flex-wrap items-center gap-3">
			<p class="text-sm font-medium text-danger-foreground">{failure}</p>
			<Button type="button" size="sm" variant="outline" onclick={() => void loadNextPage()}>
				Try again
			</Button>
		</div>
	{/if}

	{#if entries.length > 0}
		<div {@attach infiniteTrigger} class="flex min-h-12 items-center justify-center">
			{#if isLoading}
				<p class="text-sm text-muted-foreground">Loading more…</p>
			{:else if !hasMore}
				<p class="text-sm text-muted-foreground">That’s everything.</p>
			{/if}
		</div>
	{/if}
</section>

<RecordingViewer
	showRejectionSource={stage === 'rejected'}
	{entries}
	bind:selected={viewing}
	{categories}
	onReview={reviewed}
	onRemove={removed}
/>
