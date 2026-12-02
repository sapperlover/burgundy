<?php
/**
 *------
 * BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
 * CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
 * 
 * This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
 * See http://en.boardgamearena.com/#!doc/Studio for more information.
 * -----
 *
 * material.inc.php
 * CastlesOfBurgundy game material description
 *
 */

 // All in percentage relative to estate div size
$estateLeftOffset = 21.6;
$estateTopOffset = 0.4;
$spaceWidth = 14.18;
$spaceVertInterval = 13.57;

$this->pointsPerRegionSize = array ( 1=>1, 2=>3, 3=>6, 4=>10, 5=>15, 6=>21, 7=>28, 8=>36 );

$this->bonusTiles = array (
  0 => array( "type" => "animal", "size" => "large" ),
  1 => array( "type" => "building", "size" => "large" ),
  2 => array( "type" => "castle", "size" => "large" ),
  3 => array( "type" => "knowledge", "size" => "large" ),
  4 => array( "type" => "mine", "size" => "large" ),
  5 => array( "type" => "ship", "size" => "large" ),
  6 => array( "type" => "animal", "size" => "small" ),
  7 => array( "type" => "building", "size" => "small" ),
  8 => array( "type" => "castle", "size" => "small" ),
  9 => array( "type" => "knowledge", "size" => "small" ),
  10 => array( "type" => "mine", "size" => "small" ),
  11 => array( "type" => "ship", "size" => "small" ),
);

$this->mainBoardSpaces = array(
    0 => array( "color" => "yellow", "nbPl" => 3, "left" => 40.9, "top" => 0.2, "left3pl" => 45.6, "top3pl" => 2.5),
    1 => array( "color" => "beige", "nbPl" => 2, "left" => 40.9, "top" => 10.3),
    2 => array( "color" => "blue", "nbPl" => 2, "left" => 50.2, "top" => 10.3),
    3 => array( "color" => "lgreen", "nbPl" => 4, "left" => 50.2, "top" => 0.2),
    4 => array( "color" => "yellow", "nbPl" => 2, "left" => 81.9, "top" => 28.7),
    5 => array( "color" => "beige", "nbPl" => 3, "left" => 91.2, "top" => 28.7, "top3pl" => 33.7),
    6 => array( "color" => "dgreen", "nbPl" => 2, "left" => 81.9, "top" => 38.8),
    7 => array( "color" => "beige", "nbPl" => 4, "left" => 91.2, "top" => 38.8),
    8 => array( "color" => "lgreen", "nbPl" => 2, "left" => 81.9, "top" => 51.3),
    9 => array( "color" => "blue", "nbPl" => 3, "left" => 91.2, "top" => 51.3, "top3pl" => 56.3),
    10 => array( "color" => "beige", "nbPl" => 2, "left" => 81.9, "top" => 61.4),
    11 => array( "color" => "yellow", "nbPl" => 4, "left" => 91.2, "top" => 61.4),
    12 => array( "color" => "grey", "nbPl" => 4, "left" => 40.9, "top" => 90.2),
    13 => array( "color" => "blue", "nbPl" => 2, "left" => 40.9, "top" => 80.1),
    14 => array( "color" => "beige", "nbPl" => 2, "left" => 50.2, "top" => 80.1),
    15 => array( "color" => "lgreen", "nbPl" => 3, "left" => 50.2, "top" => 90.2, "left3pl" => 45.6, "top3pl" => 87.8),
    16 => array( "color" => "beige", "nbPl" => 3, "left" => 0, "top" => 51.3, "top3pl" => 56.3),
    17 => array( "color" => "grey", "nbPl" => 2, "left" => 9.3, "top" => 51.3),
    18 => array( "color" => "beige", "nbPl" => 4, "left" => 0, "top" => 61.4),
    19 => array( "color" => "yellow", "nbPl" => 2, "left" => 9.3, "top" => 61.4),
    20 => array( "color" => "dgreen", "nbPl" => 3, "left" => 0, "top" => 28.7, "top3pl" => 33.7),
    21 => array( "color" => "beige", "nbPl" => 2, "left" => 9.3, "top" => 28.7),
    22 => array( "color" => "blue", "nbPl" => 4, "left" => 0, "top" => 38.8),
    23 => array( "color" => "lgreen", "nbPl" => 2, "left" => 9.3, "top" => 38.8),
    24 => array( "color" => "black", "nbPl" => 3, "left" => 36.5, "top" => 37.3),
    25 => array( "color" => "black", "nbPl" => 2, "left" => 45.6, "top" => 37.3),
    26 => array( "color" => "black", "nbPl" => 4, "left" => 54.7, "top" => 37.3),
    27 => array( "color" => "black", "nbPl" => 2, "left" => 41.1, "top" => 45),
    28 => array( "color" => "black", "nbPl" => 2, "left" => 50.2, "top" => 45),
    29 => array( "color" => "black", "nbPl" => 4, "left" => 36.5, "top" => 52.7),
    30 => array( "color" => "black", "nbPl" => 2, "left" => 45.6, "top" => 52.7),
    31 => array( "color" => "black", "nbPl" => 3, "left" => 54.7, "top" => 52.7)
);

$this->tile = array();
for ( $i=0;$i<=4;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "warehouse", "nbAnimal" => null, "sprite_pos" => 0, "drawType" => "building" );
}
for ( $i=5;$i<=9;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "carpenter", "nbAnimal" => null, "sprite_pos" => 1, "drawType" => "building" );
}
for ( $i=10;$i<=14;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "church", "nbAnimal" => null, "sprite_pos" => 2, "drawType" => "building" );
}
for ( $i=15;$i<=19;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "market", "nbAnimal" => null, "sprite_pos" => 3, "drawType" => "building" );
}
for ( $i=20;$i<=24;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "boardinghouse", "nbAnimal" => null, "sprite_pos" => 4, "drawType" => "building" );
}
for ( $i=25;$i<=29;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "bank", "nbAnimal" => null, "sprite_pos" => 5, "drawType" => "building" );
}
for ( $i=30;$i<=34;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "cityhall", "nbAnimal" => null, "sprite_pos" => 6, "drawType" => "building" );
}
for ( $i=35;$i<=39;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "watchtower", "nbAnimal" => null, "sprite_pos" => 7, "drawType" => "building" );
}
for ( $i=40;$i<=41;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "warehouse", "nbAnimal" => null, "sprite_pos" => 8, "drawType" => "black" );
}
for ( $i=42;$i<=43;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "carpenter", "nbAnimal" => null, "sprite_pos" => 9, "drawType" => "black" );
}
for ( $i=44;$i<=45;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "church", "nbAnimal" => null, "sprite_pos" => 10, "drawType" => "black" );
}
for ( $i=46;$i<=47;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "market", "nbAnimal" => null, "sprite_pos" => 11, "drawType" => "black" );
}
for ( $i=48;$i<=49;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "boardinghouse", "nbAnimal" => null, "sprite_pos" => 12, "drawType" => "black" );
}
for ( $i=50;$i<=51;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "bank", "nbAnimal" => null, "sprite_pos" => 13, "drawType" => "black" );
}
for ( $i=52;$i<=53;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "cityhall", "nbAnimal" => null, "sprite_pos" => 14, "drawType" => "black" );
}
for ( $i=54;$i<=55;$i++ ) {
    $this->tile[$i] = array( "type" => "building", "subtype" => "watchtower", "nbAnimal" => null, "sprite_pos" => 15, "drawType" => "black" );
}
for ( $i=56;$i<=81;$i++ ) {
    $this->tile[$i] = array( "type" => "knowledge", "subtype" => null, "nbAnimal" => null, "sprite_pos" => $i-40 );
    $this->tile[$i]["drawType"] = ( in_array( $i, [62,67,69,70,79,80] ) ) ? "black" : "knowledge";
}
// subtype is also set to castle to ease testing for tile's advantage
for ( $i=82;$i<=95;$i++ ) {
    $this->tile[$i] = array( "type" => "castle", "subtype" => "castle", "nbAnimal" => null, "sprite_pos" => 42, "drawType" => "castle" );
}
 for ( $i=96;$i<=97;$i++ ) {
     $this->tile[$i] = array( "type" => "castle", "subtype" => "castle", "nbAnimal" => null, "sprite_pos" => 43, "drawType" => "black" );
 }
for ( $i=98;$i<=107;$i++ ) {
    $this->tile[$i] = array( "type" => "mine", "subtype" => null, "nbAnimal" => null, "sprite_pos" => 44, "drawType" => "mine" );
}
 for ( $i=108;$i<=109;$i++ ) {
     $this->tile[$i] = array( "type" => "mine", "subtype" => null, "nbAnimal" => null, "sprite_pos" => 45, "drawType" => "black" );
 }
for ( $i=110;$i<=129;$i++ ) {
    $this->tile[$i] = array( "type" => "ship", "subtype" => "ship", "nbAnimal" => null, "sprite_pos" => 46, "drawType" => "ship" );
}
for ( $i=130;$i<=135;$i++ ) {
    $this->tile[$i] = array( "type" => "ship", "subtype" => "ship", "nbAnimal" => null, "sprite_pos" => 47, "drawType" => "black" );
}
$this->tile[136] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 2, "sprite_pos" => 48, "drawType" => "animal" );
$this->tile[137] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 2, "sprite_pos" => 48, "drawType" => "animal" );
$this->tile[138] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 3, "sprite_pos" => 49, "drawType" => "animal" );
$this->tile[139] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 3, "sprite_pos" => 49, "drawType" => "animal" );
$this->tile[140] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 4, "sprite_pos" => 50, "drawType" => "animal" );
$this->tile[141] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 3, "sprite_pos" => 51, "drawType" => "black" );
$this->tile[142] = array( "type" => "animal", "subtype" => "chicken", "nbAnimal" => 4, "sprite_pos" => 52, "drawType" => "black" );
$this->tile[143] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 2, "sprite_pos" => 53, "drawType" => "animal" );
$this->tile[144] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 2, "sprite_pos" => 53, "drawType" => "animal" );
$this->tile[145] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 3, "sprite_pos" => 54, "drawType" => "animal" );
$this->tile[146] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 3, "sprite_pos" => 54, "drawType" => "animal" );
$this->tile[147] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 4, "sprite_pos" => 55, "drawType" => "animal" );
$this->tile[148] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 3, "sprite_pos" => 56, "drawType" => "black" );
$this->tile[149] = array( "type" => "animal", "subtype" => "cow", "nbAnimal" => 4, "sprite_pos" => 57, "drawType" => "black" );
$this->tile[150] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 2, "sprite_pos" => 58, "drawType" => "animal" );
$this->tile[151] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 2, "sprite_pos" => 58, "drawType" => "animal" );
$this->tile[152] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 3, "sprite_pos" => 59, "drawType" => "animal" );
$this->tile[153] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 3, "sprite_pos" => 59, "drawType" => "animal" );
$this->tile[154] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 4, "sprite_pos" => 60, "drawType" => "animal" );
$this->tile[155] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 3, "sprite_pos" => 61, "drawType" => "black" );
$this->tile[156] = array( "type" => "animal", "subtype" => "pig", "nbAnimal" => 4, "sprite_pos" => 62, "drawType" => "black" );
$this->tile[157] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 2, "sprite_pos" => 63, "drawType" => "animal" );
$this->tile[158] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 2, "sprite_pos" => 63, "drawType" => "animal" );
$this->tile[159] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 3, "sprite_pos" => 64, "drawType" => "animal" );
$this->tile[160] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 3, "sprite_pos" => 64, "drawType" => "animal" );
$this->tile[161] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 4, "sprite_pos" => 65, "drawType" => "animal" );
$this->tile[162] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 3, "sprite_pos" => 66, "drawType" => "black" );
$this->tile[163] = array( "type" => "animal", "subtype" => "sheep", "nbAnimal" => 4, "sprite_pos" => 67, "drawType" => "black" );

$this->scoringWithBuildingsTiles = array(
    71 => "warehouse",
    72 => "watchtower",
    73 => "carpenter",
    74 => "church",
    75 => "market",
    76 => "boardinghouse",
    77 => "bank",
    78 => "cityhall",
);

$this->trsl = array(
    "ship" => self::_("ship"),
    "building" => self::_("building"),
    "castle" => self::_("castle"),
    "knowledge" => self::_("yellow"), // Not called knowledge tiles in 2019 edition (called monastery!), so yellow is the least confusing
    "mine" => self::_("mine"),
    "animal" => self::_("animals"), // Called livestock in 2019 edition, but animal is not confusing
    "warehouse" => self::_("warehouse"),
    "carpenter" => self::_("carpenter"),
    "church" => self::_("church"),
    "market" => self::_("market"),
    "boardinghouse" => self::_("boarding house"),
    "bank" => self::_("bank"),
    "cityhall" => self::_("town hall"), // Called city hall in 1st edition, but town hall is not confusing
    "watchtower" => self::_("watchtower"),
);

$this->cltTrsl = array(
    "ship" => clienttranslate("ship"),
    "building" => clienttranslate("building"),
    "castle" => clienttranslate("castle"),
    "knowledge" => clienttranslate("yellow"), // Not called knowledge tiles in 2019 edition (called monastery!), so yellow is the least confusing
    "mine" => clienttranslate("mine"),
    "animal" => clienttranslate("animals"), // Called livestock in 2019 edition, but animal is not confusing
    "warehouse" => clienttranslate("warehouse"),
    "carpenter" => clienttranslate("carpenter"),
    "church" => clienttranslate("church"),
    "market" => clienttranslate("market"),
    "boardinghouse" => clienttranslate("boarding house"),
    "bank" => clienttranslate("bank"),
    "cityhall" => clienttranslate("town hall"), // Called city hall in 1st edition, but town hall is not confusing
    "watchtower" => clienttranslate("watchtower"),
);

$this->tilesDrawnPerType = array(
    "ship" => array(      2 => array( 2, 13 ),
                          3 => array( 2, 9, 13 ),
                          4 => array( 2, 9, 13, 22 ) ),
    "building" => array(  2 => array( 1, 10, 14, 21 ),
                          3 => array( 1, 5, 10, 14, 16, 21 ),
                          4 => array( 1, 5, 7, 10, 14, 16, 18, 21 ) ),
    "castle" => array(    2 => array( 6 ),
                          3 => array( "odd" => array( 6, 20 ), "even" => array( 6 ) ),
                          4 => array( 6, 20 ) ),
    "knowledge" => array( 2 => array( 4, 19 ),
                          3 => array( 0, 4, 19 ),
                          4 => array( 0, 4, 11, 19 ) ),
    "mine" => array(      2 => array( 17 ),
                          3 => array( "odd" => array( 17 ), "even" => array( 17, 20 ) ),
                          4 => array( 12, 17 ) ),
    "animal" => array(    2 => array( 8, 23 ),
                          3 => array( 8, 15, 23 ),
                          4 => array( 3, 8, 15, 23 ) ),
    "black" => array(     2 => array( 25, 27, 28, 30 ),
                          3 => array( 24, 25, 27, 28, 30, 31 ),
                          4 => array( 24, 25, 26, 27, 28, 29, 30, 31 ) ),
    // "cloister" => array(    2 => array( 25 ),
    //                      3 => array( 24 ),
    //                      4 => array( 24 ) ),
);

// We could compute space id's from coordinates instead of defining this array by hand,
// but this array also gives us an easy way (with isset()) to check if adjacent coords
// (computed in getAllAdjacentCoords()) are outside the estate.
$this->estateSpaceIdByCoords = array(
  0 => array( 0=>0, 1=>1, 2=>2, 3=>3 ),
  1 => array( 0=>4, 1=>5, 2=>6, 3=>7, 4=>8 ),
  2 => array( 0=>9, 1=>10, 2=>11, 3=>12, 4=>13, 5=>14 ),
  3 => array( 0=>15, 1=>16, 2=>17, 3=>18, 4=>19, 5=>20, 6=>21 ),
  4 => array( 1=>22, 2=>23, 3=>24, 4=>25, 5=>26, 6=>27 ),
  5 => array( 2=>28, 3=>29, 4=>30, 5=>31, 6=>32 ),
  6 => array( 3=>33, 4=>34, 5=>35, 6=>36 )
);

$this->estateSpacesCoords = array();
foreach ( $this->estateSpaceIdByCoords as $y => $estateLine ) {
    foreach ( $estateLine as $x => $id ) {
        $this->estateSpacesCoords[$id] = array( "x" => $x,
                                        "y" => $y,
                                        "left" => $estateLeftOffset + $x*$spaceWidth - $y*$spaceWidth/2,
                                        "top" => $estateTopOffset + $y*$spaceVertInterval,
                                        );
    }
}

$this->spaceDieValues = array(
  0 => 6, 1 => 5, 2 => 4, 3 => 3,
  4 => 2, 5 => 1, 6 => 6, 7 => 5, 8 => 4,
  9 => 5, 10 => 4, 11 => 3, 12 => 1, 13 => 2, 14 => 3,
  15 => 6, 16 => 1, 17 => 2, 18 => 6, 19 => 5, 20 => 4, 21 => 1,
  22 => 2, 23 => 5, 24 => 4, 25 => 3, 26 => 1, 27 => 2,
  28 => 6, 29 => 1, 30 => 2, 31 => 5, 32 => 6,
  33 => 3, 34 => 4, 35 => 1, 36 => 3
);

$this->spaceDieValuesBd14 = array(
  0 => 2, 1 => 5, 2 => 4, 3 => 3,
  4 => 6, 5 => 1, 6 => 6, 7 => 5, 8 => 4,
  9 => 5, 10 => 4, 11 => 3, 12 => 1, 13 => 2, 14 => 3,
  15 => 6, 16 => 1, 17 => 2, 18 => 3, 19 => 5, 20 => 4, 21 => 1,
  22 => 2, 23 => 5, 24 => 4, 25 => 6, 26 => 1, 27 => 2,
  28 => 6, 29 => 1, 30 => 2, 31 => 5, 32 => 6,
  33 => 3, 34 => 4, 35 => 1, 36 => 3
);

$this->twoSidedBoards = [ '1' => [ ['1','10'],['1','3'],['1','4'],['1','5'],['6','7'],['8','9'], ],// first edition
                          '2' => [ ['2','6'],['2','7'],['3','8'],['4','10'],['5','9'], ],// 2019 edition without border posts
];

// Keys are strings, because some board "numbers" from expansions have letters (but they should NOT contain underscores!)
// A "dieValue" value will be added afterwards for each space
$this->estateSpaces = array(
  '1' => array(
    0 => array( "type" => "animal", "region" => "0" ),
    1 => array( "type" => "castle", "region" => "1" ),
    2 => array( "type" => "castle", "region" => "1" ),
    3 => array( "type" => "knowledge", "region" => "2" ),
    4 => array( "type" => "animal", "region" => "0" ),
    5 => array( "type" => "animal", "region" => "0" ),
    6 => array( "type" => "castle", "region" => "1" ),
    7 => array( "type" => "knowledge", "region" => "2" ),
    8 => array( "type" => "building", "region" => "3" ),
    9 => array( "type" => "animal", "region" => "0" ),
    10 => array( "type" => "animal", "region" => "0" ),
    11 => array( "type" => "building", "region" => "4" ),
    12 => array( "type" => "knowledge", "region" => "2" ),
    13 => array( "type" => "building", "region" => "3" ),
    14 => array( "type" => "building", "region" => "3" ),
    15 => array( "type" => "ship", "region" => "5" ),
    16 => array( "type" => "ship", "region" => "5" ),
    17 => array( "type" => "ship", "region" => "5" ),
    18 => array( "type" => "castle", "region" => "6" ),
    19 => array( "type" => "ship", "region" => "7" ),
    20 => array( "type" => "ship", "region" => "7" ),
    21 => array( "type" => "ship", "region" => "7" ),
    22 => array( "type" => "building", "region" => "8" ),
    23 => array( "type" => "building", "region" => "8" ),
    24 => array( "type" => "mine", "region" => "9" ),
    25 => array( "type" => "building", "region" => "10" ),
    26 => array( "type" => "building", "region" => "10" ),
    27 => array( "type" => "animal", "region" => "11" ),
    28 => array( "type" => "building", "region" => "8" ),
    29 => array( "type" => "mine", "region" => "9" ),
    30 => array( "type" => "knowledge", "region" => "12" ),
    31 => array( "type" => "building", "region" => "10" ),
    32 => array( "type" => "building", "region" => "10" ),
    33 => array( "type" => "mine", "region" => "9" ),
    34 => array( "type" => "knowledge", "region" => "12" ),
    35 => array( "type" => "knowledge", "region" => "12" ),
    36 => array( "type" => "building", "region" => "10" )
  ),
  '2' => array(
    0 => array( "type" => "knowledge", "region" => "0" ),
    1 => array( "type" => "knowledge", "region" => "0" ),
    2 => array( "type" => "knowledge", "region" => "0" ),
    3 => array( "type" => "castle", "region" => "1" ),
    4 => array( "type" => "building", "region" => "2" ),
    5 => array( "type" => "building", "region" => "2" ),
    6 => array( "type" => "ship", "region" => "3" ),
    7 => array( "type" => "animal", "region" => "4" ),
    8 => array( "type" => "mine", "region" => "5" ),
    9 => array( "type" => "mine", "region" => "6" ),
    10 => array( "type" => "building", "region" => "2" ),
    11 => array( "type" => "building", "region" => "2" ),
    12 => array( "type" => "ship", "region" => "3" ),
    13 => array( "type" => "animal", "region" => "4" ),
    14 => array( "type" => "ship", "region" => "7" ),
    15 => array( "type" => "castle", "region" => "8" ),
    16 => array( "type" => "building", "region" => "2" ),
    17 => array( "type" => "ship", "region" => "9" ),
    18 => array( "type" => "castle", "region" => "10" ),
    19 => array( "type" => "knowledge", "region" => "11" ),
    20 => array( "type" => "building", "region" => "12" ),
    21 => array( "type" => "ship", "region" => "7" ),
    22 => array( "type" => "knowledge", "region" => "13" ),
    23 => array( "type" => "ship", "region" => "9" ),
    24 => array( "type" => "building", "region" => "14" ),
    25 => array( "type" => "animal", "region" => "15" ),
    26 => array( "type" => "knowledge", "region" => "11" ),
    27 => array( "type" => "building", "region" => "12" ),
    28 => array( "type" => "building", "region" => "14" ),
    29 => array( "type" => "building", "region" => "14" ),
    30 => array( "type" => "animal", "region" => "15" ),
    31 => array( "type" => "building", "region" => "16" ),
    32 => array( "type" => "mine", "region" => "17" ),
    33 => array( "type" => "animal", "region" => "15" ),
    34 => array( "type" => "animal", "region" => "15" ),
    35 => array( "type" => "building", "region" => "16" ),
    36 => array( "type" => "castle", "region" => "18" )
  ),
  '3' => array(
    0 => array( "type" => "animal", "region" => "0" ),
    1 => array( "type" => "animal", "region" => "0" ),
    2 => array( "type" => "animal", "region" => "0" ),
    3 => array( "type" => "animal", "region" => "0" ),
    4 => array( "type" => "ship", "region" => "1" ),
    5 => array( "type" => "ship", "region" => "1" ),
    6 => array( "type" => "castle", "region" => "2" ),
    7 => array( "type" => "ship", "region" => "3" ),
    8 => array( "type" => "ship", "region" => "3" ),
    9 => array( "type" => "building", "region" => "4" ),
    10 => array( "type" => "mine", "region" => "5" ),
    11 => array( "type" => "knowledge", "region" => "6" ),
    12 => array( "type" => "knowledge", "region" => "6" ),
    13 => array( "type" => "ship", "region" => "3" ),
    14 => array( "type" => "building", "region" => "7" ),
    15 => array( "type" => "building", "region" => "4" ),
    16 => array( "type" => "building", "region" => "4" ),
    17 => array( "type" => "knowledge", "region" => "6" ),
    18 => array( "type" => "castle", "region" => "8" ),
    19 => array( "type" => "knowledge", "region" => "6" ),
    20 => array( "type" => "building", "region" => "7" ),
    21 => array( "type" => "building", "region" => "7" ),
    22 => array( "type" => "building", "region" => "4" ),
    23 => array( "type" => "building", "region" => "4" ),
    24 => array( "type" => "knowledge", "region" => "6" ),
    25 => array( "type" => "knowledge", "region" => "6" ),
    26 => array( "type" => "building", "region" => "7" ),
    27 => array( "type" => "building", "region" => "7" ),
    28 => array( "type" => "castle", "region" => "9" ),
    29 => array( "type" => "animal", "region" => "10" ),
    30 => array( "type" => "mine", "region" => "11" ),
    31 => array( "type" => "mine", "region" => "11" ),
    32 => array( "type" => "castle", "region" => "12" ),
    33 => array( "type" => "building", "region" => "13" ),
    34 => array( "type" => "animal", "region" => "10" ),
    35 => array( "type" => "ship", "region" => "14" ),
    36 => array( "type" => "building", "region" => "15" )
  ),
  '4' => array(
    0 => array( "type" => "castle", "region" => "0" ),
    1 => array( "type" => "animal", "region" => "1" ),
    2 => array( "type" => "building", "region" => "2" ),
    3 => array( "type" => "ship", "region" => "3" ),
    4 => array( "type" => "animal", "region" => "1" ),
    5 => array( "type" => "animal", "region" => "1" ),
    6 => array( "type" => "building", "region" => "2" ),
    7 => array( "type" => "ship", "region" => "3" ),
    8 => array( "type" => "ship", "region" => "3" ),
    9 => array( "type" => "building", "region" => "2" ),
    10 => array( "type" => "building", "region" => "2" ),
    11 => array( "type" => "building", "region" => "2" ),
    12 => array( "type" => "ship", "region" => "3" ),
    13 => array( "type" => "castle", "region" => "4" ),
    14 => array( "type" => "mine", "region" => "5" ),
    15 => array( "type" => "animal", "region" => "6" ),
    16 => array( "type" => "animal", "region" => "6" ),
    17 => array( "type" => "animal", "region" => "6" ),
    18 => array( "type" => "knowledge", "region" => "7" ),
    19 => array( "type" => "knowledge", "region" => "7" ),
    20 => array( "type" => "mine", "region" => "5" ),
    21 => array( "type" => "ship", "region" => "8" ),
    22 => array( "type" => "building", "region" => "9" ),
    23 => array( "type" => "castle", "region" => "10" ),
    24 => array( "type" => "knowledge", "region" => "7" ),
    25 => array( "type" => "building", "region" => "11" ),
    26 => array( "type" => "building", "region" => "11" ),
    27 => array( "type" => "building", "region" => "11" ),
    28 => array( "type" => "building", "region" => "9" ),
    29 => array( "type" => "mine", "region" => "12" ),
    30 => array( "type" => "building", "region" => "11" ),
    31 => array( "type" => "knowledge", "region" => "13" ),
    32 => array( "type" => "knowledge", "region" => "13" ),
    33 => array( "type" => "ship", "region" => "14" ),
    34 => array( "type" => "building", "region" => "11" ),
    35 => array( "type" => "knowledge", "region" => "13" ),
    36 => array( "type" => "castle", "region" => "15" )
  ),
  '5' => array(
    0 => array( "type" => "animal", "region" => "0" ),
    1 => array( "type" => "building", "region" => "1" ),
    2 => array( "type" => "building", "region" => "1" ),
    3 => array( "type" => "ship", "region" => "2" ),
    4 => array( "type" => "animal", "region" => "0" ),
    5 => array( "type" => "animal", "region" => "0" ),
    6 => array( "type" => "building", "region" => "1" ),
    7 => array( "type" => "mine", "region" => "3" ),
    8 => array( "type" => "mine", "region" => "3" ),
    9 => array( "type" => "building", "region" => "4" ),
    10 => array( "type" => "castle", "region" => "5" ),
    11 => array( "type" => "knowledge", "region" => "6" ),
    12 => array( "type" => "ship", "region" => "7" ),
    13 => array( "type" => "ship", "region" => "7" ),
    14 => array( "type" => "ship", "region" => "7" ),
    15 => array( "type" => "building", "region" => "4" ),
    16 => array( "type" => "building", "region" => "4" ),
    17 => array( "type" => "animal", "region" => "8" ),
    18 => array( "type" => "knowledge", "region" => "6" ),
    19 => array( "type" => "castle", "region" => "9" ),
    20 => array( "type" => "building", "region" => "10" ),
    21 => array( "type" => "building", "region" => "10" ),
    22 => array( "type" => "knowledge", "region" => "11" ),
    23 => array( "type" => "castle", "region" => "12" ),
    24 => array( "type" => "animal", "region" => "8" ),
    25 => array( "type" => "knowledge", "region" => "6" ),
    26 => array( "type" => "ship", "region" => "13" ),
    27 => array( "type" => "building", "region" => "10" ),
    28 => array( "type" => "building", "region" => "14" ),
    29 => array( "type" => "animal", "region" => "8" ),
    30 => array( "type" => "building", "region" => "15" ),
    31 => array( "type" => "castle", "region" => "16" ),
    32 => array( "type" => "ship", "region" => "13" ),
    33 => array( "type" => "knowledge", "region" => "17" ),
    34 => array( "type" => "knowledge", "region" => "17" ),
    35 => array( "type" => "building", "region" => "15" ),
    36 => array( "type" => "mine", "region" => "18" )
  ),
  '6' => array(
    0 => array( "type" => "knowledge", "region" => "0" ),
    1 => array( "type" => "knowledge", "region" => "0" ),
    2 => array( "type" => "castle", "region" => "1" ),
    3 => array( "type" => "ship", "region" => "2" ),
    4 => array( "type" => "knowledge", "region" => "0" ),
    5 => array( "type" => "building", "region" => "3" ),
    6 => array( "type" => "building", "region" => "3" ),
    7 => array( "type" => "ship", "region" => "2" ),
    8 => array( "type" => "building", "region" => "4" ),
    9 => array( "type" => "animal", "region" => "5" ),
    10 => array( "type" => "animal", "region" => "5" ),
    11 => array( "type" => "mine", "region" => "6" ),
    12 => array( "type" => "ship", "region" => "2" ),
    13 => array( "type" => "building", "region" => "4" ),
    14 => array( "type" => "building", "region" => "4" ),
    15 => array( "type" => "knowledge", "region" => "7" ),
    16 => array( "type" => "building", "region" => "8" ),
    17 => array( "type" => "building", "region" => "8" ),
    18 => array( "type" => "castle", "region" => "9" ),
    19 => array( "type" => "ship", "region" => "2" ),
    20 => array( "type" => "building", "region" => "4" ),
    21 => array( "type" => "building", "region" => "4" ),
    22 => array( "type" => "knowledge", "region" => "7" ),
    23 => array( "type" => "building", "region" => "8" ),
    24 => array( "type" => "building", "region" => "8" ),
    25 => array( "type" => "mine", "region" => "10" ),
    26 => array( "type" => "ship", "region" => "2" ),
    27 => array( "type" => "building", "region" => "4" ),
    28 => array( "type" => "knowledge", "region" => "7" ),
    29 => array( "type" => "mine", "region" => "11" ),
    30 => array( "type" => "animal", "region" => "12" ),
    31 => array( "type" => "animal", "region" => "12" ),
    32 => array( "type" => "ship", "region" => "2" ),
    33 => array( "type" => "castle", "region" => "13" ),
    34 => array( "type" => "animal", "region" => "12" ),
    35 => array( "type" => "animal", "region" => "12" ),
    36 => array( "type" => "castle", "region" => "14" )
  ),
  '7' => array(
    0 => array( "type" => "knowledge", "region" => "0" ),
    1 => array( "type" => "castle", "region" => "1" ),
    2 => array( "type" => "castle", "region" => "1" ),
    3 => array( "type" => "ship", "region" => "2" ),
    4 => array( "type" => "knowledge", "region" => "0" ),
    5 => array( "type" => "animal", "region" => "3" ),
    6 => array( "type" => "animal", "region" => "3" ),
    7 => array( "type" => "animal", "region" => "3" ),
    8 => array( "type" => "ship", "region" => "2" ),
    9 => array( "type" => "ship", "region" => "4" ),
    10 => array( "type" => "mine", "region" => "5" ),
    11 => array( "type" => "building", "region" => "6" ),
    12 => array( "type" => "building", "region" => "6" ),
    13 => array( "type" => "mine", "region" => "7" ),
    14 => array( "type" => "animal", "region" => "8" ),
    15 => array( "type" => "ship", "region" => "4" ),
    16 => array( "type" => "knowledge", "region" => "9" ),
    17 => array( "type" => "building", "region" => "6" ),
    18 => array( "type" => "building", "region" => "6" ),
    19 => array( "type" => "building", "region" => "6" ),
    20 => array( "type" => "animal", "region" => "8" ),
    21 => array( "type" => "building", "region" => "10" ),
    22 => array( "type" => "building", "region" => "11" ),
    23 => array( "type" => "knowledge", "region" => "9" ),
    24 => array( "type" => "building", "region" => "6" ),
    25 => array( "type" => "building", "region" => "6" ),
    26 => array( "type" => "animal", "region" => "8" ),
    27 => array( "type" => "building", "region" => "10" ),
    28 => array( "type" => "building", "region" => "11" ),
    29 => array( "type" => "ship", "region" => "12" ),
    30 => array( "type" => "mine", "region" => "13" ),
    31 => array( "type" => "knowledge", "region" => "14" ),
    32 => array( "type" => "building", "region" => "10" ),
    33 => array( "type" => "ship", "region" => "12" ),
    34 => array( "type" => "castle", "region" => "15" ),
    35 => array( "type" => "castle", "region" => "15" ),
    36 => array( "type" => "knowledge", "region" => "14" )
  ),
  '8' => array(
    0 => array( "type" => "building", "region" => "0" ),
    1 => array( "type" => "building", "region" => "0" ),
    2 => array( "type" => "ship", "region" => "1" ),
    3 => array( "type" => "building", "region" => "2" ),
    4 => array( "type" => "ship", "region" => "3" ),
    5 => array( "type" => "castle", "region" => "4" ),
    6 => array( "type" => "knowledge", "region" => "5" ),
    7 => array( "type" => "castle", "region" => "6" ),
    8 => array( "type" => "building", "region" => "2" ),
    9 => array( "type" => "building", "region" => "7" ),
    10 => array( "type" => "knowledge", "region" => "8" ),
    11 => array( "type" => "mine", "region" => "9" ),
    12 => array( "type" => "knowledge", "region" => "5" ),
    13 => array( "type" => "knowledge", "region" => "5" ),
    14 => array( "type" => "ship", "region" => "10" ),
    15 => array( "type" => "building", "region" => "7" ),
    16 => array( "type" => "animal", "region" => "11" ),
    17 => array( "type" => "knowledge", "region" => "8" ),
    18 => array( "type" => "mine", "region" => "9" ),
    19 => array( "type" => "animal", "region" => "11" ),
    20 => array( "type" => "knowledge", "region" => "5" ),
    21 => array( "type" => "building", "region" => "12" ),
    22 => array( "type" => "ship", "region" => "13" ),
    23 => array( "type" => "animal", "region" => "11" ),
    24 => array( "type" => "animal", "region" => "11" ),
    25 => array( "type" => "animal", "region" => "11" ),
    26 => array( "type" => "mine", "region" => "14" ),
    27 => array( "type" => "building", "region" => "12" ),
    28 => array( "type" => "building", "region" => "15" ),
    29 => array( "type" => "castle", "region" => "16" ),
    30 => array( "type" => "animal", "region" => "11" ),
    31 => array( "type" => "castle", "region" => "17" ),
    32 => array( "type" => "ship", "region" => "18" ),
    33 => array( "type" => "building", "region" => "15" ),
    34 => array( "type" => "ship", "region" => "19" ),
    35 => array( "type" => "building", "region" => "20" ),
    36 => array( "type" => "building", "region" => "20" )
  ),
  '9' => array(
    0 => array( "type" => "building", "region" => "0" ),
    1 => array( "type" => "building", "region" => "0" ),
    2 => array( "type" => "castle", "region" => "1" ),
    3 => array( "type" => "knowledge", "region" => "2" ),
    4 => array( "type" => "building", "region" => "0" ),
    5 => array( "type" => "building", "region" => "0" ),
    6 => array( "type" => "animal", "region" => "3" ),
    7 => array( "type" => "animal", "region" => "3" ),
    8 => array( "type" => "ship", "region" => "4" ),
    9 => array( "type" => "building", "region" => "0" ),
    10 => array( "type" => "building", "region" => "0" ),
    11 => array( "type" => "animal", "region" => "3" ),
    12 => array( "type" => "animal", "region" => "3" ),
    13 => array( "type" => "ship", "region" => "4" ),
    14 => array( "type" => "ship", "region" => "4" ),
    15 => array( "type" => "castle", "region" => "5" ),
    16 => array( "type" => "knowledge", "region" => "6" ),
    17 => array( "type" => "knowledge", "region" => "6" ),
    18 => array( "type" => "mine", "region" => "7" ),
    19 => array( "type" => "ship", "region" => "4" ),
    20 => array( "type" => "castle", "region" => "8" ),
    21 => array( "type" => "knowledge", "region" => "9" ),
    22 => array( "type" => "ship", "region" => "10" ),
    23 => array( "type" => "ship", "region" => "10" ),
    24 => array( "type" => "knowledge", "region" => "6" ),
    25 => array( "type" => "mine", "region" => "7" ),
    26 => array( "type" => "building", "region" => "11" ),
    27 => array( "type" => "animal", "region" => "12" ),
    28 => array( "type" => "knowledge", "region" => "13" ),
    29 => array( "type" => "building", "region" => "11" ),
    30 => array( "type" => "building", "region" => "11" ),
    31 => array( "type" => "building", "region" => "11" ),
    32 => array( "type" => "animal", "region" => "12" ),
    33 => array( "type" => "mine", "region" => "14" ),
    34 => array( "type" => "castle", "region" => "15" ),
    35 => array( "type" => "building", "region" => "11" ),
    36 => array( "type" => "building", "region" => "11" )
  ),
  '10' => array(
    0 => array( "type" => "ship", "region" => "0" ),
    1 => array( "type" => "building", "region" => "1" ),
    2 => array( "type" => "animal", "region" => "2" ),
    3 => array( "type" => "castle", "region" => "3" ),
    4 => array( "type" => "animal", "region" => "4" ),
    5 => array( "type" => "ship", "region" => "0" ),
    6 => array( "type" => "building", "region" => "1" ),
    7 => array( "type" => "animal", "region" => "2" ),
    8 => array( "type" => "building", "region" => "5" ),
    9 => array( "type" => "animal", "region" => "4" ),
    10 => array( "type" => "animal", "region" => "4" ),
    11 => array( "type" => "animal", "region" => "4" ),
    12 => array( "type" => "building", "region" => "1" ),
    13 => array( "type" => "knowledge", "region" => "6" ),
    14 => array( "type" => "building", "region" => "5" ),
    15 => array( "type" => "building", "region" => "1" ),
    16 => array( "type" => "building", "region" => "1" ),
    17 => array( "type" => "building", "region" => "1" ),
    18 => array( "type" => "building", "region" => "1" ),
    19 => array( "type" => "building", "region" => "1" ),
    20 => array( "type" => "knowledge", "region" => "6" ),
    21 => array( "type" => "castle", "region" => "7" ),
    22 => array( "type" => "knowledge", "region" => "8" ),
    23 => array( "type" => "knowledge", "region" => "8" ),
    24 => array( "type" => "mine", "region" => "9" ),
    25 => array( "type" => "knowledge", "region" => "10" ),
    26 => array( "type" => "mine", "region" => "11" ),
    27 => array( "type" => "ship", "region" => "12" ),
    28 => array( "type" => "building", "region" => "13" ),
    29 => array( "type" => "building", "region" => "13" ),
    30 => array( "type" => "mine", "region" => "9" ),
    31 => array( "type" => "knowledge", "region" => "10" ),
    32 => array( "type" => "ship", "region" => "12" ),
    33 => array( "type" => "castle", "region" => "14" ),
    34 => array( "type" => "ship", "region" => "15" ),
    35 => array( "type" => "ship", "region" => "15" ),
    36 => array( "type" => "castle", "region" => "16" )
  ),
//  '14' => array(
//     0 => array( "type" => "building", "region" => "0" ),
//     1 => array( "type" => "building", "region" => "0" ),
//     2 => array( "type" => "building", "region" => "0" ),
//     3 => array( "type" => "castle", "region" => "1" ),
//     4 => array( "type" => "castle", "region" => "2" ),
//     5 => array( "type" => "building", "region" => "0" ),
//     6 => array( "type" => "building", "region" => "0" ),
//     7 => array( "type" => "mine", "region" => "3" ),
//     8 => array( "type" => "mine", "region" => "3" ),
//     9 => array( "type" => "knowledge", "region" => "4" ),
//     10 => array( "type" => "knowledge", "region" => "4" ),
//     11 => array( "type" => "animal", "region" => "5" ),
//     12 => array( "type" => "mine", "region" => "3" ),
//     13 => array( "type" => "knowledge", "region" => "6" ),
//     14 => array( "type" => "knowledge", "region" => "6" ),
//     15 => array( "type" => "ship", "region" => "7" ),
//     16 => array( "type" => "ship", "region" => "7" ),
//     17 => array( "type" => "animal", "region" => "5" ),
//     18 => array( "type" => "building", "region" => "8" ),
//     19 => array( "type" => "knowledge", "region" => "6" ),
//     20 => array( "type" => "animal", "region" => "9" ),
//     21 => array( "type" => "animal", "region" => "9" ),
//     22 => array( "type" => "building", "region" => "10" ),
//     23 => array( "type" => "ship", "region" => "7" ),
//     24 => array( "type" => "building", "region" => "8" ),
//     25 => array( "type" => "animal", "region" => "9" ),
//     26 => array( "type" => "animal", "region" => "9" ),
//     27 => array( "type" => "castle", "region" => "11" ),
//     28 => array( "type" => "building", "region" => "10" ),
//     29 => array( "type" => "castle", "region" => "12" ),
//     30 => array( "type" => "ship", "region" => "13" ),
//     31 => array( "type" => "building", "region" => "14" ),
//     32 => array( "type" => "building", "region" => "14" ),
//     33 => array( "type" => "building", "region" => "10" ),
//     34 => array( "type" => "ship", "region" => "13" ),
//     35 => array( "type" => "ship", "region" => "13" ),
//     36 => array( "type" => "knowledge", "region" => "15" )
//   ),
);

foreach ( $this->estateSpaces as $boardNb => &$board ) {
  if ( $boardNb === '14' ) {
    for ( $spaceId=0; $spaceId<=36; $spaceId++ ) {
        $board[$spaceId]['dieValue'] =$this->spaceDieValuesBd14[$spaceId];
    }
  }
  else {
    for ( $spaceId=0; $spaceId<=36; $spaceId++ ) {
      $board[$spaceId]['dieValue'] =$this->spaceDieValues[$spaceId];
    }
  }
}
unset($board);
