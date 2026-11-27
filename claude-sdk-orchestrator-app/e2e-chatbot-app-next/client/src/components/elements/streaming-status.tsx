import { cn } from '@/lib/utils';
import { Loader2Icon } from 'lucide-react';
import { memo } from 'react';
import { formatAgentName } from './agent-trace';

type StreamingStatusLineProps = {
  currentAgentName: string | null;
  completedSteps: number;
  className?: string;
};

/**
 * Brief 1-line status shown during streaming.
 * Displays current agent name and completed step count with pulsing indicator.
 */
export const StreamingStatusLine = memo(
  ({
    currentAgentName,
    completedSteps,
    className,
  }: StreamingStatusLineProps) => {
    return (
      <div
        className={cn(
          'flex items-center gap-2 rounded-md border bg-muted/30 px-3 py-2 text-muted-foreground text-xs',
          className,
        )}
      >
        <Loader2Icon className="size-3 animate-spin text-blue-500" />
        <span>
          Working
          {currentAgentName
            ? ` with ${formatAgentName(currentAgentName)}`
            : ''}
          ...
        </span>
        {completedSteps > 0 && (
          <span className="text-muted-foreground/70">
            ({completedSteps} {completedSteps === 1 ? 'step' : 'steps'} completed)
          </span>
        )}
      </div>
    );
  },
);

StreamingStatusLine.displayName = 'StreamingStatusLine';
