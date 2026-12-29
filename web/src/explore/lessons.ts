/** The words and starting points of each lesson. Facts about real radomes carry their source. */

import type { Construction, Shape } from '../data/types';

export type LessonId = 'thickness' | 'sandwich' | 'steer' | 'nose' | 'challenge';

export interface Lesson {
  id: LessonId;
  tab: string;
  title: string;
  text: string[];
  start: { shape: Shape; construction?: Construction; thickness_m?: number; theta: number };
  /** What can be changed. */
  wall: boolean;
  steer: boolean;
}

/** The challenge. The least thickness is a rule of the game, not a calculation of strength. */
export const GOAL = { percent: 80, least_m: 3e-3 };

// 39 ft, foam sandwich with glass-fibre skins, tuned to 2.7 to 3.0 GHz (waves of 10 to 11 cm):
// https://roc.noaa.gov/wsr88d/Engineering/NEXRADTechInfo.aspx
const WEATHER_DOME =
  'The domes over weather radars in the United States are sandwiches like this. They are 11.9 m across, more than 100 waves wide. The one here is a small model, 16.5 cm across and 5.5 waves wide.';

export const LESSONS: Lesson[] = [
  {
    id: 'thickness',
    tab: 'Thickness',
    title: 'How thick should it be?',
    text: [
      'A radome is a shell that keeps wind and rain off a radar. The radar\u2019s wave has to get through it.',
      'Pull the wall thicker and watch the wave. Can you find a thick wall that still lets the beam out?',
    ],
    start: { shape: 'dome', construction: 'solid', thickness_m: 0.75e-3, theta: 0 },
    wall: true,
    steer: false,
  },
  {
    id: 'sandwich',
    tab: 'Sandwich',
    title: 'Make it light',
    text: [
      'A thick wall of glass fibre is heavy. A sandwich is lighter: two thin skins with foam between them. Change the foam and find the gap that works best.',
      WEATHER_DOME,
    ],
    start: { shape: 'dome', construction: 'sandwich', thickness_m: 12e-3, theta: 0 },
    wall: true,
    steer: false,
  },
  {
    id: 'steer',
    tab: 'Steering',
    title: 'Point the beam',
    text: [
      'Nothing in this antenna moves. It is 24 small antennas side by side, and each row sends its wave a moment after the row before it. That tilts the beam.',
      'Drag the end of the dashed line.',
    ],
    start: { shape: 'dome', construction: 'sandwich', thickness_m: 6e-3, theta: 20 },
    wall: false,
    steer: true,
  },
  {
    id: 'nose',
    tab: 'Nose cone',
    title: 'Dome or nose cone?',
    text: [
      'A pointed nose slips through the air better than a dome. But straight ahead, the wave now meets the wall at a slant instead of head on.',
      'This wall works well under the dome. Switch between the shapes and steer the beam. Where does the nose hold back the most?',
    ],
    start: { shape: 'nose', construction: 'solid', thickness_m: 6.75e-3, theta: 0 },
    wall: false,
    steer: true,
  },
  {
    id: 'challenge',
    tab: 'Challenge',
    title: 'Design a nose cone',
    text: [
      `Make a nose cone that keeps the beam at ${GOAL.percent}% or more in every direction from 0\u00b0 to 50\u00b0.`,
      'Rule of the game: at least 3 mm of glass fibre, or of foam between two skins, so that it can take a knock.',
    ],
    start: { shape: 'nose', construction: 'solid', thickness_m: 3.75e-3, theta: 0 },
    wall: true,
    steer: true,
  },
];
