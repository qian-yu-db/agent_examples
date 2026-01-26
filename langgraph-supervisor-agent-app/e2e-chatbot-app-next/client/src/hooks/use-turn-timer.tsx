import { useEffect, useRef, useState } from 'react';

const MS_IN_S = 1000;
const TICK_INTERVAL = 1000;

export type TurnTimerState = {
  duration: number;
  isRunning: boolean;
};

/**
 * Hook to track elapsed time for an assistant turn.
 *
 * Uses the turn start time passed from the parent component (Messages)
 * which is set when status becomes 'submitted'. This ensures accurate
 * timing that works through proxies where streaming status may not
 * be properly forwarded.
 *
 * @param turnStartTime - Timestamp when the turn started (from Messages component)
 * @param isActiveTurn - Whether the turn is still active (submitted or streaming)
 */
export const useTurnTimer = (
  turnStartTime: number | null,
  isActiveTurn: boolean,
): TurnTimerState => {
  const [duration, setDuration] = useState(0);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Update duration based on start time
  useEffect(() => {
    if (turnStartTime === null) {
      return;
    }

    // Calculate initial duration
    setDuration(Math.round((Date.now() - turnStartTime) / MS_IN_S));

    // Set up interval for updates while turn is active
    if (isActiveTurn) {
      intervalRef.current = setInterval(() => {
        setDuration(Math.round((Date.now() - turnStartTime) / MS_IN_S));
      }, TICK_INTERVAL);

      return () => {
        if (intervalRef.current) {
          clearInterval(intervalRef.current);
          intervalRef.current = null;
        }
      };
    }
  }, [turnStartTime, isActiveTurn]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, []);

  return {
    duration,
    isRunning: isActiveTurn && turnStartTime !== null,
  };
};
