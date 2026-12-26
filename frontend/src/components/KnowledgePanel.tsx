import { ExternalLink, ShieldCheck } from "lucide-react";
import { asArray, asRecord } from "../lib/format";
import { Chip, InfoNote, SectionLabel } from "./ui";

/** Renders the backend's local MITRE ATT&CK-aligned knowledge entry for a category. */
export function KnowledgePanel({
  knowledge,
  investigationSteps,
}: {
  knowledge: unknown;
  investigationSteps?: string[];
}) {
  const k = asRecord(knowledge);
  const mitre = asArray(k.mitre_techniques);
  const indicators = asArray<string>(k.indicators);
  const controls = asArray<string>(k.defensive_controls);
  const steps = investigationSteps && investigationSteps.length ? investigationSteps : asArray<string>(k.investigation_steps);
  const references = asArray<{ title?: string; url?: string }>(k.references);
  const hasContent = k.description || mitre.length || indicators.length;

  return (
    <div className="space-y-4">
      {k.description && <p className="text-sm leading-relaxed text-ink/90">{k.description}</p>}
      {!hasContent && <p className="text-sm text-muted">No knowledge entry is available for this category.</p>}

      {mitre.length > 0 && (
        <div>
          <SectionLabel>MITRE ATT&amp;CK context (contextual association, not attribution)</SectionLabel>
          <div className="space-y-2">
            {mitre.map((m: any, i: number) => (
              <div key={`${m.id ?? i}`} className="panel-2 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  {m.id && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">{m.id}</Chip>}
                  <span className="text-sm font-semibold text-ink">{m.name}</span>
                  {m.tactic && <span className="text-[11px] text-muted">Tactic: {m.tactic}{m.tactic_id ? ` (${m.tactic_id})` : ""}</span>}
                  {m.url && (
                    <a href={m.url} target="_blank" rel="noreferrer noopener" className="link ml-auto inline-flex items-center gap-1 text-xs">
                      ATT&amp;CK <ExternalLink size={12} />
                    </a>
                  )}
                </div>
                {m.justification && <p className="mt-1.5 text-xs leading-relaxed text-muted">{m.justification}</p>}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        {indicators.length > 0 && (
          <div>
            <SectionLabel>Indicators</SectionLabel>
            <ul className="list-disc space-y-1 pl-5 text-xs leading-relaxed text-ink/85">
              {indicators.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        )}
        {controls.length > 0 && (
          <div>
            <SectionLabel>Defensive controls</SectionLabel>
            <ul className="list-disc space-y-1 pl-5 text-xs leading-relaxed text-ink/85">
              {controls.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {steps.length > 0 && (
        <div>
          <SectionLabel>Suggested investigation steps</SectionLabel>
          <ol className="list-decimal space-y-1 pl-5 text-xs leading-relaxed text-ink/85">
            {steps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
        </div>
      )}

      {references.length > 0 && (
        <div>
          <SectionLabel>References</SectionLabel>
          <ul className="space-y-1 text-xs">
            {references.map((r, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <ShieldCheck size={13} className="mt-0.5 shrink-0 text-accent" />
                {r.url ? (
                  <a href={r.url} target="_blank" rel="noreferrer noopener" className="link inline-flex items-center gap-1">
                    {r.title || r.url} <ExternalLink size={11} />
                  </a>
                ) : (
                  <span className="text-muted">{r.title}</span>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {k.caveat && <InfoNote tone="warn">{k.caveat}</InfoNote>}
      {k.disclaimer && <p className="text-[11px] leading-relaxed text-muted">{k.disclaimer}</p>}
    </div>
  );
}
